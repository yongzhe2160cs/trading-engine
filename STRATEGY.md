# Strategy: Time-Series Momentum (TSMOM)

This document explains the one strategy that survived validation — what it is in
plain English, the math behind it, why it works on crypto, how it was validated,
the key findings, and what was refuted along the way.

The short version: **buy what's been going up, sell what's been going down, size
each position so they all carry the same risk, and rebalance once a day.** On
the BTC/ETH/SOL book over 5.4 years, net of realistic costs and funding, that is
a statistically significant edge (HAC p = 0.008) with a −19% max drawdown. Almost
nothing else was.

---

## 1. What TSMOM is, in plain English

Time-Series Momentum (Moskowitz, Ooi & Pedersen, 2012) is one of the most
robust effects in all of quantitative finance — documented across decades and
dozens of asset classes (equities, bonds, commodities, FX). The idea is almost
embarrassingly simple:

> **If an asset's price is higher than it was N periods ago, go long. If it's
> lower, go short. Hold until the next rebalance, then re-check.**

That's the *direction*. The second ingredient is *sizing*. Instead of betting a
fixed dollar amount, TSMOM **vol-targets**: it takes a bigger position when the
asset is calm and a smaller one when it's wild, so that every position is scaled
to contribute roughly the same amount of risk. A 20%-vol target means "size each
leg so its annualised volatility is about 20%."

Why those two pieces together?

- **Direction (trend)** captures the empirical fact that price moves persist over
  weeks-to-months more often than chance — driven by under-reaction to news,
  herding, and risk-management flows.
- **Vol-targeting** keeps a single volatile asset (crypto is *very* volatile)
  from dominating the book, and automatically de-risks when the market gets
  turbulent. It is also what gives the strategy its defensive character: in a
  crash, realised vol spikes, the position shrinks, and the book sidesteps much
  of the drawdown a buy-and-hold investor eats.

---

## 2. The math

For each asset, at the close of bar *t*:

**Direction** — the sign of the trailing return over a lookback of `lb` bars:

```
        ┌  +1   if  close_t / close_{t-lb} − 1  > 0    (uptrend → long)
dir_t = │   0   if  exactly flat
        └  −1   if  < 0                                 (downtrend → short)
```

**Realised volatility** — annualised std of log returns over a window:

```
ret_t      = ln(close_t / close_{t-1})
vol_t      = stdev(ret over vol_window) × √(bars_per_year)
```

**Position weight** — vol target divided by realised vol, capped by leverage:

```
weight_t   = clip( target_vol / vol_t , 0 , max_leverage )
position_t = dir_t × weight_t
```

So `position_t` is a signed fraction of capital: e.g. +0.8 = long, sized to 80%
notional; −0.3 = short, 30% notional.

**Rebalance throttle** — the position is only *updated* every `rebalance` bars
and **held (forward-filled)** in between:

```
if t is a rebalance bar:  hold position_t
else:                     carry the position from the last rebalance bar
```

With `rebalance = 24` on 1h bars, that's a once-a-day update.

**Leak-freeness** — the position decided at the close of bar *t* earns the return
realised over *t → t+1*:

```
gross_t = position_t × (close_{t+1} / close_t − 1)
```

**Costs** — transaction cost on the *change* in position, plus funding on the
*held* notional at each 8h settlement:

```
turnover_t = |position_t − position_{t-1}|
cost_t     = turnover_t × (fee_bps + slippage_bps)/1e4
           + |position_t| × funding_bps/1e4   (only at 00/08/16 UTC bars)
net_t      = gross_t − cost_t
```

**Portfolio** — each of the 3 majors is independently vol-targeted, then capital
is split equally and the per-asset net returns are averaged each bar. Because
each leg already targets the same vol, equal-weighting *N* imperfectly-correlated
legs cuts portfolio vol toward `target_vol / √N_eff` — the diversification that
lifts the book's risk-adjusted return (and t-stat) above any single name.

The reference implementation is `strategy/tsmom.py`
(`tsmom_signals`, `backtest_tsmom`, `backtest_tsmom_portfolio`,
`latest_target_positions`).

---

## 3. Why it works on crypto specifically

- **Crypto trends hard and trends long.** Retail-driven, narrative-driven, with
  reflexive leverage cycles — the persistence that momentum harvests is unusually
  strong. A 30-day lookback (`lb = 720` hours) sits in the sweet spot: long
  enough to ignore intraday noise, short enough to turn before a trend fully
  exhausts.
- **Vol-targeting tames the volatility.** Crypto realised vol routinely runs
  3–5× the 20% target, so the position is usually *fractional* (avg exposure
  ~0.32×). That's a feature: the book is rarely fully invested, so when a crash
  comes it's already small, and the −19% drawdown is far shallower than buy &
  hold's −50%+.
- **Both directions pay.** Unlike the EMA strategy (where shorts bled), TSMOM's
  short leg *contributes* — the long 2022 bear market was shortable, and the
  long-short book (t = 2.19) beats long-only (t = 1.61).
- **Low turnover survives costs.** At a daily rebalance, turnover is low enough
  that the ~1 bp/8h funding and ~10 bp round-trip costs don't eat the edge. This
  is the whole ballgame on 1h crypto: the strategies that died (XSMOM, funding
  arb, stat-arb, even the EMA cross) all died to turnover × cost.

---

## 4. The validation methodology

A strategy here does not earn deployment by looking good on one backtest. It has
to pass a deliberately adversarial pipeline. The story of TSMOM *is* the story of
that pipeline, each step its own findings doc in `results/`:

1. **First flag — a single 70/30 split** (`TSMOM_FINDINGS.md`). An ETH edge
   appeared (lb=336, OOS Sharpe ~1.22, +44.7% vs B&H −21.7%, OOS > IS). Promising
   — but one split proves nothing.

2. **Multi-fold fold-stability test** (`TSMOM_VALIDATION.md`). Re-run across many
   walk-forward folds, asking whether the across-fold mean Sharpe is *reliably*
   positive (|t| ≥ 2 over folds with enough trades). This **downgraded** the ETH
   result to borderline and isolated **SOL lb=720** as the only config clearing
   the bar at both 6 and 12 folds. Low-power, hard-to-fool test.

3. **High-power return-level test** (`TSMOM_SIGNIFICANCE_FINDINGS.md`,
   `analysis/significance.py`). Newey-West (HAC) t-stat on the mean return —
   correcting for autocorrelation — plus a Politis-Romano stationary-bootstrap
   Sharpe confidence interval. This **agreed** SOL lb=720 was the genuine name.

4. **Universe study** (`TSMOM_UNIVERSE_FINDINGS.md`,
   `run_tsmom_universe.py`). Tested the textbook "just add more assets" fix on 11
   coins. It was **refuted**: the naive 11-asset pool (t = 0.54) is far *weaker*
   than the 3-major book (t = 2.19). Crypto momentum is asset-heterogeneous —
   SOL/ETH/AVAX carry it; LTC is *anti*-momentum (wf t = −2.74). Even a leak-free
   filter that drops past-negative-Sharpe names only reaches t = 0.93. Breadth
   dilutes here; it doesn't diversify.

5. **Funding** (`TSMOM_FUNDING_FINDINGS.md`). The holding cost the turnover-only
   screen had missed for a ~97%-in book. Modeled conservatively (two-sided drag =
   upper bound). SOL survives realistic funding (observed signed funding is only
   ~0.14–0.23 bp/8h), breaking only near a worst-case ~0.7–1.0 bp/8h.

6. **The breakthrough — rebalance cadence** (`TSMOM_REBALANCE_FINDINGS.md`). The
   screen had been re-targeting *every hour* (~66× turnover/yr), churning the
   book on vol noise. Switching to a **daily** rebalance — the only economically
   sane live choice — roughly *doubles* net Sharpe and flips the verdict to
   **significant on both frameworks**: return-level ETH p = 0.015, SOL p = 0.007,
   **3-major book p = 0.008** (all bootstrap CIs exclude 0, net of 1 bp/8h
   funding); fold test SOL (t = 2.18) and BTC (t = 2.02) pass at 12 folds where
   hourly passed *none*. The 8/12/24h cadences all improved together → a real
   cost artifact removed, not a number fished.

7. **Robustness sweeps** (`TSMOM_SIZING_FINDINGS.md`, in the rebalance doc):
   - **Lookback** is a *plateau*, not a knife-edge: significant for lb ~600–840
     (25–35 days), peaking ~720, decaying smoothly outside. Short (≤14d) and
     very-long (≥50d) lookbacks fail. 720 is central, not peak-picked.
   - **Rebalance phase**: 21 of 24 daily offsets are HAC-significant — not a
     magic hour.
   - **Sizing**: the leverage cap barely binds (avg exposure ~0.32× since crypto
     vol ≫ the 20% target), so deploy at cap = 1.0 (Sharpe 1.14 vs 1.15 at 2.0)
     with zero liquidation risk. The −19% max drawdown is *leverage-invariant* —
     a property of the signal, not the sizing.

8. **Recent holdout** (`TSMOM_HOLDOUT_FINDINGS.md`, `run_tsmom_holdout.py`). The
   most conservative test: lock the deployable config, report the book over the
   most recent N months with *no in-window fitting*, vs equal-weight buy & hold.
   - Last 12 months: **TSMOM +6.1%** (Sharpe 0.44, −12% DD) vs **B&H −35.0%** →
     +41 pt edge. Timing protected capital through the bear, on unseen data.
   - Last 6 months: −5.4% vs −30.9% (+26 pt).
   - Last 3 months: −6.6% vs +5.5% (−12 pt) — the honest **momentum-crash**
     caveat: momentum lags sharp V-shaped reversals.

9. **Programmatic gate** (`analysis/tsmom_gate.py`). All of the above collapsed
   into one go/no-go: PASS iff the 3-major book is return-level significant AND
   SOL clears the fold |t| ≥ 2 bar, net of funding. `python -m analysis.tsmom_gate`
   exits 0 when deploy-eligible. It currently PASSES.

---

## 5. The deployable configuration

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Lookback | **720 bars (30 d)** | Central in the significant plateau, not peak-fished |
| Vol window | 336 bars (14 d) | Realised-vol estimation horizon |
| Target vol | **20% annualised** | Standard MOP target |
| Max leverage | **1.0** | Cap barely binds; 1.0 = zero liquidation risk, same Sharpe |
| Rebalance | **24 bars (daily)** | The breakthrough — kills turnover churn |
| Universe | **BTC, ETH, SOL** (equal capital) | Breadth refuted; majors carry the edge |
| Funding assumption | 1 bp/8h (conservative) | Two-sided drag = upper bound |

**Per-asset character:** SOL is the strongest single name and the one that clears
the fold bar; ETH is independently significant; BTC is the laggard (it
contributes via diversification, not standalone strength).

---

## 6. What was refuted (and why that matters)

Refutation is a feature. Each killed strategy sharpens what the survivor's edge
actually is, and each is reproducible from its module + findings doc.

| Strategy | What it tried | Why it failed |
|----------|---------------|---------------|
| **EMA crossover** (`signals.py`) | Fast/slow EMA cross + filters | Massively *under*-participates (~16–60 trades/symbol in 5.4y, ~1% in market). Captured 0.3% of SOL's +10,908% 2021. Fails `edge_gate`. Selectivity itself isn't edge here. |
| **XSMOM** (`xsmom.py`) | Rank the universe, long winners / short losers | Dollar-neutral insignificant (HAC p = 0.17), 73–85% DD — the short leg is toxic (crypto losers squeeze). Long-only (Sharpe 0.95) is statistically *indistinguishable from buy & hold* (0.88) — just beta, −86% DD. Ranking adds nothing; *timing* (TSMOM) is the edge. |
| **Funding-rate arb** (`funding_arb.py`) | Delta-neutral carry on funding | Mean funding (~0.14–0.23 bp/interval) ≪ the ~30 bp two-leg round-trip cost. Threshold entry churns and bleeds ~−12% APR; only hold-forever could work, and its 1.5–2.5% gross carry dies under borrow cost. |
| **BTC–ETH stat-arb** (`stat_arb.py`) | Kalman dynamic-hedge mean reversion | Machinery is correct (profitable on synthetic cointegrated data) but the pair doesn't revert fast enough at 1h to beat two-leg costs — every real config loses (OOS Sharpe −0.6 to −8.9). Needs finer frequency or a cointegration gate. |

**The unifying lesson:** high-turnover strategies on 1h crypto bars are
cost-dominated. The survivor is the one that is *directional* and *low-turnover*.
The same cost discipline that killed the others is exactly what revealed TSMOM's
edge — until the rebalance was throttled to daily, even TSMOM was borderline.

### Alternative data (one more near-miss)

Three keyless feeds were tested with the same HAC/bootstrap/holdout discipline
(`NEW_DATA_SOURCES_FINDINGS.md`):

- **Implied vol (Deribit DVOL)** — the *one genuine* signal: high/rising IV
  predicts a positive next-day BTC return (HAC t ≈ 2.5–2.9, p < 0.02; the crypto
  "VIX-spike-rebound"). But folding it into TSMOM (`iv_overlay.py`) is
  **Sharpe-neutral** (±0.04): r² < 1% is too small to lift a book that already
  vol-targets on correlated realised vol. Validated, gate-passing, ships **OFF**.
- **Funding-as-sentiment** — zero next-day predictive power (all p > 0.5).
  Refuted.
- **On-chain (MVRV, exchange flows)** — does not survive once a one-day on-chain
  look-ahead is removed; the leak had manufactured a wrong-signed "alpha."
  Refuted.

Price-based trend timing remains the edge. Richer data adds at most a small,
non-additive tilt.

---

## 7. Honest caveats

- **Momentum crashes.** TSMOM lags sharp V-shaped reversals (see the −3-month
  holdout). Expect underperformance at major regime turns.
- **Edge is concentrated in SOL.** The 3-major book passes, but it leans on SOL;
  the book is more fragile than a "diversified across 3 names" framing suggests.
- **Modeled funding is an upper bound.** Real signed funding is small and a short
  can earn it — so realistic performance is likely *better* than the conservative
  backtest, but monitor realised funding against the ~0.7 bp/8h break-even.
- **Not yet wired to live execution.** The live trader still runs the EMA
  strategy. Deploying TSMOM needs a daily-rebalance loop diffing
  `latest_target_positions()` against live — testnet first. See
  [RUNBOOK.md](RUNBOOK.md) and [ARCHITECTURE.md](ARCHITECTURE.md) §7.
- **Don't config-fish.** Per-symbol samples are small. The plateau/phase/sizing
  sweeps exist precisely so the chosen config is *central*, not peak-picked. Re-
  optimising on every new month of data is the fastest way to overfit this book.
