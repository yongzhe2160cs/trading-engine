# Order-Execution Optimisation — Findings

Goal: minimise the cost of getting in and out of positions. Five levers were
modelled — limit (post-only) entry, intrabar entry timing, TWAP order splitting,
Bybit fee tiers, and a live post-only execution path with market fallback.

**Testbed.** All quantitative studies run on the **TSMOM book** (`strategy/tsmom`),
not the EMA-cross engine. TSMOM is vol-targeted and near-always-in, so it churns
real turnover every rebalance and execution cost is *first-order*. The EMA-cross
book sits in the market ~1% of the time, so its execution cost is noise — the
wrong place to measure execution quality. Data: cached real Bybit 1h OHLCV for
BTC / ETH / SOL, ~47,380 bars each (~5.4y), TSMOM lookback 720.

Reproduce: `python run_execution_study.py --lookback 720 --json results/execution_study.json`

> **Reading the numbers.** Per-bar costs compound over 5.4 years on a leveraged,
> vol-targeted book, so the cumulative-% figures are best read as
> **sensitivities, not P&L forecasts**. The robust, transferable results are the
> **per-turnover bps savings**, the **Sharpe deltas**, and the **signs** of each
> effect. Costs use the signed convention: positive = cost to trader.

---

## 1. Limit (post-only) entry vs market entry  — **adopt**

Post a passive limit at mid instead of crossing the spread. Model: with
probability *p* the order rests and fills as **maker** (fee/rebate, no spread);
with probability *1−p* it misses and we chase with a **taker** (taker + slippage +
an adverse-fill penalty, because the fills you miss are the ones where price ran
away). Both regimes trade the identical position path; only per-turnover cost differs.

At the default assumptions (taker 5.5bps, slippage 5bps, maker 2bps, adverse 1bp):

| metric | market (taker) | limit @ 70% fill |
|---|---|---|
| cost per unit turnover | **10.50 bps** | **4.85 bps** |
| breakeven fill prob | — | **10.5%** |

| symbol | mkt Sharpe | limit Sharpe | ΔSharpe | mkt cum.ret | limit cum.ret | uplift |
|---|---|---|---|---|---|---|
| BTC | 0.29 | 0.66 | **+0.36** | +24% | +86% | +62 pp |
| ETH | 0.69 | 1.03 | **+0.34** | +95% | +186% | +92 pp |
| SOL | 1.01 | 1.20 | **+0.20** | +175% | +244% | +69 pp |

**Conclusion — adopt.** Passive entry roughly **halves** per-turnover cost
(10.5 → 4.85 bps), which lifts cumulative return by **+62 to +92 pp** and Sharpe by
**+0.20 to +0.36** on every symbol. The breakeven fill rate is only **~10.5%**:
passive entry pays off unless fewer than ~1 in 10 limits fill, so the conclusion is
robust to pessimistic fill assumptions. The fill-prob sweep (cumulative return
uplift vs market, pp) is monotonic and positive across the entire range:

```
fill   50%   60%   70%   80%   90%  100%
BTC     38    50    62    76    90   105   pp
ETH     57    74    92   111   131   153   pp
SOL     44    56    69    82    96   110   pp
```

Even at a 50% fill rate the uplift is large and positive; the dependency on the
exact fill assumption is mild. This is the single highest-value execution change.

## 2. Intrabar entry timing (open / close / VWAP)  — **no free lunch**

Average gap of each reference vs the bar open, on real 1h OHLCV (VWAP ≈ typical
price (H+L+C)/3):

| symbol | close vs open | VWAP vs open | intrabar range |
|---|---|---|---|
| BTC | +0.40 bps | −0.36 bps | 84 bps |
| ETH | +0.55 bps | −0.74 bps | 110 bps |
| SOL | +1.55 bps | +0.17 bps | 165 bps |

**Conclusion.** Every reference sits within ~1.5 bp of the open on average, and
**VWAP is within ~0.7 bp of the open** — an order of magnitude smaller than the
spread/fee (10.5 bps). So *when* in the bar you execute barely moves your average
fill; timing alone is second-order, and the spread (lever 1) is where the money is.
Filling at the open (the engine's convention) is already as good as VWAP on
average. (Closes drift slightly *above* opens — mild intrabar momentum, consistent
with crypto continuation — so chasing the close is marginally worse for entries.)

## 3. TWAP / order splitting  — **adopt for large orders (>0.5% of daily volume)**

Split a parent order into 3 child clips over 3 bars. Linear impact model
(`impact_coef=0.1`); per-bar drift (timing risk) = the asset's realised hourly
return vol. Parent sized at **1% of median daily volume** — squarely in the
"large order" regime. At 1h bars, 1% of *daily* volume is ~27–29% of a single
*bar's* volume, so one-shot market impact is large and splitting it pays:

| symbol | participation (of 1 bar) | 1-shot impact | TWAP impact | impact saved | timing risk | **net** |
|---|---|---|---|---|---|---|
| BTC | 27.6% | 275.7 bps | 91.9 bps | +183.8 bps | 63.1 bps | **+120.7 bps** |
| ETH | 29.3% | 293.4 bps | 97.8 bps | +195.6 bps | 82.5 bps | **+113.1 bps** |
| SOL | 29.1% | 291.1 bps | 97.0 bps | +194.1 bps | 124.2 bps | **+69.9 bps** |

**Conclusion — split large orders.** For an order at the task's >0.5%-of-daily
threshold, a 3-way TWAP cuts one-shot impact by ~2/3 (linear impact → clip cost is
quadratic in size, so 3 clips each pay ~1/3 the per-unit impact). The impact saved
(184–196 bps) **outweighs** the added timing/execution risk (63–124 bps), netting
**+70 to +121 bps**. The benefit shrinks as orders get smaller (impact falls
faster than timing risk), so this is a *large-order* tool: below the participation
where impact ≈ timing risk, don't bother. The TSMOM book's own rebalance clips are
typically far below 1% of daily volume, so for routine trading this is moot — but
the `twap_cost_bps` helper is in place to size the split whenever a position does
get large relative to liquidity.

## 4. Fee tiers by account size  — **material at scale**

Bybit VIP ladder, 30d volume estimated as equity × 0.5 daily turnover × 30. Tiers
span Non-VIP (taker 5.5bps, maker +2.0bps) → Supreme (taker 2.5bps, maker
**−1.5bps**, a rebate). Round-trip taker+slippage cost falls 10.5bps → 7.5bps:

| symbol | retail cum.ret | top-tier cum.ret | cost-drag saved vs retail |
|---|---|---|---|
| BTC | +24% | +54% | +21.6 pp |
| ETH | +95% | +139% | +20.5 pp |
| SOL | +175% | +209% | +11.9 pp |

**Conclusion.** Fee tier is account-size-dependent and not a knob most accounts can
turn, but two things matter: (a) the cost-drag saving is real (+12 to +22 pp over
the period) and grows with turnover, and (b) at upper tiers the **maker fee goes
negative** (a rebate) — which makes the passive-entry strategy in lever 1 *even
more* attractive, since resting orders are then paid to provide liquidity.

## 5. Post-only live execution path  — **shipped, default off**

`execution/broker.py`:
- `Broker.place_order(..., post_only=True)` → submits a Bybit **PostOnly** (maker-
  only) limit; the exchange cancels rather than crossing as taker.
- `get_order` / `order_filled` / `cancel_order` for order lifecycle.
- **`PostOnlyExecutor`** — a per-symbol state machine: post passive, retry each bar,
  and **fall back to a market order after N unfilled bars** (default 2) so the
  position never drifts indefinitely from target.

Wired into `live/trader.py` behind `POST_ONLY` (env / `config.settings`, **default
`False`** → behaviour identical to before). Enable with `POST_ONLY=true` once fill
rates are validated on the venue.

---

## Bottom line

| lever | verdict | why |
|---|---|---|
| **Limit/post-only entry** | **Adopt** | ~halves per-turnover cost (10.5→4.85bps); breakeven fill only ~10.5%; +0.20–0.36 Sharpe and +62–92 pp return on every symbol |
| Entry timing (open/close/VWAP) | Neutral | <1.5 bp effect; VWAP ≈ open; dominated by the spread |
| TWAP splitting | **Adopt for large orders** | at 1% of daily volume (~28% of a bar) a 3-way split nets +70–121 bps; benefit fades for small clips |
| Fee tiers | Adopt at scale | +12–22 pp cost-drag saved; maker rebate at top tiers compounds lever 1 |
| Post-only live path | Shipped (opt-in) | maker-first with bounded market fallback |

The single highest-value, always-on execution change is **passive (post-only)
entry**: it lifts both return and Sharpe on every symbol and is robust to
pessimistic fill assumptions (breakeven ~10.5%). **TWAP splitting** is the right
tool *conditionally* — for orders large relative to bar liquidity. Engine support
(`run_backtest(post_only_entry=...)`) and a live execution path (`PostOnlyExecutor`)
are both in place; both default off so nothing changes until explicitly enabled.

*Caveat:* these are model results. The maker-fill probability (70%), the
adverse-fill penalty (1 bp) and the impact coefficient (0.1) are assumptions — the
live `PostOnlyExecutor` exists precisely to measure the *real* fill rate on the
venue, which should replace the assumed 70% before sizing up.
