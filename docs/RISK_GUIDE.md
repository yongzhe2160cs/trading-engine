# Risk Guide

This guide documents every risk parameter the engine exposes: what it does, why it
exists, its recommended range, and how the pieces compose into a position size and a set
of circuit breakers. It is the operator's reference for `config/settings.RiskParams` and
`risk/manager.py`.

Read alongside:

- `risk/manager.py` — the `RiskManager` and `Position` implementation.
- `config/settings.py` — `RiskParams`, `CORR_GROUP`, execution & funding constants.
- [`SIGNAL_GUIDE.md`](SIGNAL_GUIDE.md) — how a *target weight* is produced before risk
  sizing.
- [`LIVE_CHECKLIST.md`](../LIVE_CHECKLIST.md) and [`RUNBOOK.md`](../RUNBOOK.md) — the
  operational go/no-go and incident procedures.

> **Design principle.** The *same* `RiskManager` instance type runs in both the backtest
> engine and the live trader, so risk logic cannot diverge between them. If a backtest
> respects a limit, live respects the identical limit.

---

## 1. The core idea: fixed-fractional risk

The foundational sizing rule (`size_position`) makes every losing trade cost roughly the
same fraction of equity:

```
risk_amount = equity × risk_per_trade          # e.g. 1% of equity
stop_dist   = |entry − stop_loss|              # the "1R" distance
contracts   = risk_amount / stop_dist          # base-currency units
```

If the stop is hit, you lose exactly `risk_per_trade` of equity (before slippage). Stops
that are *further* away buy *fewer* contracts; tight stops buy more. This decouples
position size from price level and ties it to **risk**, not notional.

On top of that base size, five multiplicative adjustments are applied **in order**:

1. **Correlation discount** — shrink when a correlated name is already open.
2. **ADX-strength scaling** — grow proportionally to trend strength.
3. **Volatility-regime sizing** — shrink in high-vol, grow in low-vol regimes.
4. **Drawdown de-risk** — graduated cut (½ / flat) by drawdown band.
5. **Portfolio-VaR cap** — proportional cut when 1-day VaR exceeds the limit.

Adjustments 3–5 are **opt-in dynamic-risk overlays**, off by default, so the baseline
engine behaviour is unchanged unless you enable them per run.

---

## 2. Core risk parameters (`RiskParams`)

These are **on by default** and govern every trade.

| Parameter | Default | Recommended range | Purpose |
| --- | --- | --- | --- |
| `risk_per_trade` | `0.01` (1 %) | 0.005–0.02 | Fraction of equity risked per trade (the loss if the stop is hit). The single most important knob — it scales everything. |
| `max_open_trades` | `3` | 1–5 | Max concurrent positions across all symbols. Caps how many bets are live at once. |
| `max_daily_loss` | `0.03` (3 %) | 0.02–0.05 | **Circuit breaker:** halt all trading if today's PnL drops below −3 %. |
| `max_total_dd` | `0.10` (10 %) | 0.05–0.20 | **Circuit breaker:** halt if drawdown from peak equity exceeds 10 %. |
| `min_rrr` | `1.5` | ≥ 1.2 | Minimum reward-to-risk ratio to accept a trade. Rejects setups whose TP is too close relative to the stop. |
| `max_symbol_daily_loss` | `0.02` (2 %) | 0.01–0.03 | Per-symbol daily-loss limit: block *new* entries on a symbol that lost > 2 % of equity today (other symbols keep trading). |
| `corr_discount` | `0.50` | 0.3–0.7 | Reduce risk by this fraction per already-open correlated position (see `CORR_GROUP`). |
| `max_portfolio_heat` | `0.03` (3 %) | 0.02–0.06 | **Circuit breaker:** block new entries when total open risk `Σ(sl_dist × size)/equity` reaches 3 %. |
| `max_consec_losses` | `4` | 3–6 (0 = off) | Pause trading after N consecutive losing trades. |
| `consec_loss_cooldown` | `168` bars | 24–336 | Bars to wait after hitting the consecutive-loss limit (168 = 7 days on 1h). |
| `adx_size_scale` | `True` | — | Scale size up with trend strength (ADX). |
| `adx_size_scale_max` | `1.50` | 1.0–2.0 | Cap on ADX scaling (1.5× normal size at ADX = 2× threshold). |
| `adx_threshold_ref` | `25.0` | mirror strategy | ADX reference for scaling (mirrors `StrategyParams.adx_threshold`). |

### Reading the defaults

- **`risk_per_trade = 1 %` is conservative.** With `max_open_trades = 3` and the
  correlation discount, the worst-case simultaneous stop-out is well under 3 %, which is
  why `max_daily_loss` sits at 3 %.
- **The three circuit breakers (`max_daily_loss`, `max_total_dd`, `max_portfolio_heat`)
  are independent.** Any one tripping halts/blocks trading. `max_daily_loss` and
  `max_total_dd` *latch* (set `_halted = True`) until an operator calls `resume()`;
  `max_portfolio_heat`, `max_open_trades`, and the per-symbol limit are *soft* (they block
  new entries but don't latch).

---

## 3. How sizing composes (the five adjustments)

`size_position(entry, sl, symbol, adx_value, vol_rank)` applies the adjustments in this
exact order. Each is a multiplier on `risk_amount`; all but the first two are no-ops when
their overlay is disabled.

### 3.1 Correlation discount

When a correlated symbol (in `CORR_GROUP`) is already open, doubling up doesn't double
diversification — so risk is discounted:

```python
factor = max(0.1, 1.0 − n_correlated_open × corr_discount)
risk_amount × = factor      # never below a 10% floor
```

With `corr_discount = 0.5`, one open correlated name halves the size of the next; two open
would floor at 10 %. `CORR_GROUP` is BTC/ETH/SOL (in both `:USDT` and plain forms). The
legacy `corr_discount` and the `corr_combined_enable` overlay are the *same mechanism*;
the overlay just lets you flip to `corr_combined_scale` instead.

### 3.2 ADX-strength scaling

Bigger size in stronger trends, capped:

```python
if adx_value > adx_threshold_ref:
    scale = min(adx_size_scale_max, adx_value / adx_threshold_ref)
    risk_amount × = scale
```

At ADX = 50 with `adx_threshold_ref = 25`, scale would be 2.0 but is capped at
`adx_size_scale_max = 1.5`. **This applies to the EMA-cross live path**, where ADX is a
signal input; the TSMOM book is vol-targeted and does not use it.

> **Historical note.** A live bug once left ADX scaling silently *off* because
> `adx_value` wasn't threaded into `size_position`. It's now passed on entry and covered
> by tests — see [`STRATEGY.md`](../STRATEGY.md) round 8.

### 3.3–3.5 Dynamic-risk overlays

See §4. In order: vol-regime scale, drawdown scale, VaR scale. If `risk_amount` ends ≤ 0
(e.g. the drawdown overlay says "flat"), size is `0.0`.

The final size is floored to 4 decimal places (`floor(size × 10_000) / 10_000`) to avoid
sub-tick noise.

---

## 4. Dynamic-risk overlays (opt-in)

All four are **off by default** (`*_enable = False`) so the baseline engine is unchanged.
Enable per run to compare (`run_dynamic_risk_compare.py`). They were validated as
available tools, not mandatory defaults — see [`DYNAMIC_RISK_FINDINGS.md`](../DYNAMIC_RISK_FINDINGS.md).

### 4.1 Portfolio Value-at-Risk constraint

| Parameter | Default | Purpose |
| --- | --- | --- |
| `var_enable` | `False` | Master switch. |
| `var_limit` | `0.04` | Max tolerated 1-day VaR (4 % of equity). |
| `var_confidence` | `0.95` | Historical-simulation confidence level. |
| `var_window` | `252` | Rolling lookback in **daily** observations. |

When the estimated 1-day VaR (via `historical_var()`, the loss at the `confidence`
quantile of the empirical return distribution) exceeds `var_limit`, **all** new sizes are
scaled by `var_limit / current_var` to bring projected VaR back to the limit. Feed it via
`set_var()`; the multiplier comes from `var_scale()`.

### 4.2 Drawdown-based de-risking

| Parameter | Default | Purpose |
| --- | --- | --- |
| `dd_scale_enable` | `False` | Master switch. |
| `dd_soft` | `0.10` | Drawdown that triggers half-size. |
| `dd_soft_scale` | `0.50` | …the reduced factor. |
| `dd_hard` | `0.15` | Drawdown that forces flat (size 0 + close positions). |

A graduated state machine (`full` → `soft` → `flat`) with **high-water-mark hysteresis**:
once you cross `dd_soft` you size at half; cross `dd_hard` and you go flat and close out.
**Full size only resumes once equity reclaims its prior peak** — not on a partial bounce.
Drive it with `mark_to_market()` each bar (so it reacts to *unrealised* drawdown, not just
closes); `derisk_flat()` tells the trader to flatten.

### 4.3 Volatility-regime sizing

| Parameter | Default | Purpose |
| --- | --- | --- |
| `vol_regime_enable` | `False` | Master switch. |
| `vol_regime_window` | `20` | Realised-vol lookback (bars). |
| `vol_regime_hist` | `252` | Percentile history (bars). |
| `vol_regime_hi_pct` | `0.75` | ≥ this percentile ⇒ high-vol regime. |
| `vol_regime_lo_pct` | `0.25` | ≤ this percentile ⇒ low-vol regime. |
| `vol_regime_hi_scale` | `0.50` | Halve size in high-vol. |
| `vol_regime_lo_scale` | `1.50` | 1.5× size in low-vol. |
| `vol_regime_cap` | `2.00` | Hard cap from this overlay. |

Rank current realised vol against its own history; shrink in the top quartile, grow in the
bottom quartile. Pass the percentile rank as `vol_rank` to `size_position`.

> **Note for TSMOM.** The validated TSMOM book is *already* vol-targeted, so it absorbs
> vol-regime effects intrinsically — the Session-8 study found this overlay (and a
> vol-of-vol variant) **refuted** as an *additional* layer on TSMOM (see
> [the session-8 memory](../analysis/research/research_long_short.py) and findings docs).
> The overlay is for the discrete EMA-cross path.

### 4.4 Correlation-aware combined sizing

| Parameter | Default | Purpose |
| --- | --- | --- |
| `corr_combined_enable` | `False` | Use this overlay instead of legacy `corr_discount`. |
| `corr_combined_scale` | `0.50` | Discount per additional correlated open position. |

Mechanically identical to §3.1; flip `corr_combined_enable` to source the discount from
`corr_combined_scale`.

---

## 5. Circuit breakers — `can_trade()`

Before any new entry the trader calls `can_trade(symbol)`, which returns `(allowed,
reason)`. The checks, in order:

1. **Manual halt** (`_halted`) → `"manual halt"`.
2. **Daily loss** below `−max_daily_loss` → **latches** `_halted`, returns
   `"daily loss limit"`.
3. **Drawdown** above `max_total_dd` → **latches** `_halted`, returns `"max drawdown"`.
4. **Concurrent positions** ≥ `max_open_trades` → `"max open trades"`.
5. **Portfolio heat** ≥ `max_portfolio_heat` → `"portfolio heat …"`.
6. **Consecutive losses** ≥ `max_consec_losses` → `"consecutive losses …"`.
7. **Per-symbol daily loss** below `−equity × max_symbol_daily_loss` →
   `"{symbol} daily loss limit"`.

**Latching vs soft.** Breakers 2–3 set `_halted` and stay tripped until an operator calls
`resume()` — this is intentional: a portfolio-level breach is a "stop and investigate"
event, not something to silently recover from. Breakers 4–7 are evaluated fresh each call
and clear on their own when conditions improve.

> **Zero-equity guard.** The drawdown/daily-loss math is guarded against a zero-equity
> divide (the fail-open `ZeroDivisionError` fixed in PR #147 — see
> [security-risk-audit memory](../README.md)). Don't remove the `> 0` checks.

### Streak & PnL bookkeeping

Call after **every** closed trade so the breakers see reality:

- `record_trade_result(pnl)` — updates the consecutive-loss counter (reset on a win).
- `record_trade_pnl(symbol, pnl)` — accumulates per-symbol daily PnL.

A live bug once left these *dead* (counters never updated), silently disabling the
consec-loss and per-symbol breakers; closing now routes through `_record_close()`. If you
add a new close path, wire both calls.

---

## 6. State persistence & restart safety

Circuit-breaker state is **not** safe to lose on restart — a crashed-and-restarted
process must not silently re-arm a tripped breaker. `RiskManager.snapshot()` /
`restore_snapshot()` serialise the durable state:

```python
{
  "equity": ..., "peak_equity": ..., "daily_start": ...,
  "day": "2026-05-30", "halted": true,
  "symbol_daily_pnl": {...}, "consec_losses": 3,
}
```

The TSMOM daemon (`live/tsmom_daemon.py`) persists this alongside its position book and
**reconciles against the exchange on startup**. If `halted` was `true` when the process
died, it stays halted after restart until an operator resumes — exactly the desired
behaviour.

---

## 7. Funding as a risk (TSMOM)

For the always-in TSMOM book, **funding is a first-class risk**, not a rounding error. A
trend follower tends to sit on the crowded side that *pays* funding. The system tracks
realised funding against a break-even accrual:

| Constant (`config/settings.py`) | Default | Purpose |
| --- | --- | --- |
| `FUNDING_BPS` | `1.0` | Modeled per-8h funding rate (conservative drag) used in backtests. |
| `FUNDING_HOURS` | `(0, 8, 16)` | UTC settlement hours. |
| `FUNDING_BREAKEVEN_BPS` | `0.7` | Per-8h break-even accrual on open notional. While realised funding stays at/below this, the book is "break-even on funding". |
| `FUNDING_ALERT_OVERSHOOT` | `0.20` | Fire an alert once cumulative realised funding exceeds the cumulative break-even by 20 %. |

`live/metrics.py` writes the equity/PnL/realised-funding time-series each heartbeat and
exposes it at `GET /api/metrics/live` and `GET /metrics` (Prometheus). **If the funding
alert fires, the modeled edge is eroding** — see [`RUNBOOK.md`](../RUNBOOK.md) §8 for the
response. The signal-level funding analysis is in [`SIGNAL_GUIDE.md`](SIGNAL_GUIDE.md) §5.

---

## 8. Recommended configurations

### Conservative (recommended starting point)

```python
RiskParams(
    risk_per_trade=0.01,        # 1%
    max_open_trades=3,
    max_daily_loss=0.03,        # 3%
    max_total_dd=0.10,          # 10%
    max_portfolio_heat=0.03,    # 3%
    max_consec_losses=4,
    corr_discount=0.50,
)
```

These are the shipped defaults. Start here on testnet, watch the breakers, and only loosen
after a clean forward test.

### Defensive (after a drawdown, or in a regime you distrust)

Enable the drawdown overlay and tighten the daily loss:

```python
RiskParams(
    risk_per_trade=0.005,       # halve per-trade risk
    max_daily_loss=0.02,
    dd_scale_enable=True, dd_soft=0.08, dd_hard=0.12,
)
```

### What **not** to do

- **Don't raise `risk_per_trade` above ~2 %** without re-deriving the worst-case
  simultaneous stop-out against `max_daily_loss`. They must be consistent.
- **Don't disable the circuit breakers** (`max_daily_loss=0`, `max_total_dd=0`) on a live
  account. They are the last line of defence.
- **Don't tune risk params on synthetic data** — the standing project warning. Risk limits
  are about *survival under the worst real path*, not optimising a backtest curve.

---

## 9. Quick reference — `RiskManager` API

| Method / property | Use |
| --- | --- |
| `update_equity(eq)` | Roll daily/peak references; call on equity change. |
| `mark_to_market(mtm)` | Update HWM + de-risk from unrealised equity (no sizing change). |
| `can_trade(symbol)` → `(bool, reason)` | Gate every new entry. |
| `size_position(entry, sl, symbol, adx_value, vol_rank)` | Risk-based size with all adjustments. |
| `check_rrr(entry, sl, tp, side)` | Reject sub-`min_rrr` trades. |
| `register_position(pos)` / `close_position(symbol)` | Track open positions. |
| `record_trade_result(pnl)` / `record_trade_pnl(symbol, pnl)` | Update breaker counters after a close. |
| `resume()` | Clear a latched halt (operator action). |
| `snapshot()` / `restore_snapshot(d)` | Crash-safe persistence. |
| `.portfolio_heat` / `.drawdown` / `.daily_pnl_pct` | Live read-outs. |

---

*See also:* [`SIGNAL_GUIDE.md`](SIGNAL_GUIDE.md),
[`DEPLOYMENT_GUIDE.md`](DEPLOYMENT_GUIDE.md), [`LIVE_CHECKLIST.md`](../LIVE_CHECKLIST.md),
[`RUNBOOK.md`](../RUNBOOK.md), [`DYNAMIC_RISK_FINDINGS.md`](../DYNAMIC_RISK_FINDINGS.md).
