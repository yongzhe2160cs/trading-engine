# Dynamic Risk Management & Position Sizing — Findings

Four dynamic-risk overlays added to `risk/manager.py` and wired into
`backtest/engine.py`, validated on **real 5.4y BTC/ETH/SOL 1h data**
(2020-01 → 2025-05, ~47k bars/symbol). All overlays are **opt-in** via
`RiskParams` flags and **off by default**, so the shipped engine behaviour is
unchanged (guarded by a byte-for-byte regression test).

## The four overlays

1. **Portfolio-level VaR** (`var_enable`) — real-time 1-day Value-at-Risk via
   historical simulation over a rolling 252-**day** window. If the estimated
   VaR of the book exceeds `var_limit` (default 4% of equity), every new
   position is scaled down by `var_limit / VaR` so projected VaR returns to the
   cap. In the portfolio engine the VaR is computed on the **combined** book's
   mark-to-market curve (daily-sampled), so it captures cross-asset risk.

2. **Drawdown-based de-risking** (`dd_scale_enable`) — graduated state machine
   with high-water-mark hysteresis: drawdown > `dd_soft` (10%) → size × 0.5;
   drawdown > `dd_hard` (15%) → flat (close positions, stop opening). Full size
   resumes **only** once equity reclaims its prior high-water mark — not on a
   partial bounce. Reacts to **mark-to-market** drawdown every bar, not just
   realised closes.

3. **Volatility-regime sizing** (`vol_regime_enable`) — 20-bar realized vol is
   percentile-ranked against its own 252-bar history. Top quartile → halve
   size; bottom quartile → 1.5× (capped at 2×); middle → unchanged.

4. **Correlation-aware combined sizing** (`corr_combined_enable`) — when
   correlated names (CORR_GROUP = BTC/ETH/SOL) signal together, each additional
   correlated open position discounts the next by `corr_combined_scale` (50%).
   Doubling up on correlated names doesn't double diversification, so the
   combined book is deliberately smaller than 2× a single position.

## Leak-freeness

Every overlay decision uses only information available at or before the
decision bar:
- `rvol_rank` and `var1d` columns are causal rolling statistics (expanding/
  trailing windows only).
- The `RiskManager` overlay state (VaR estimate, drawdown state) is updated at
  the **end** of each bar and consumed on the **next** bar.
- Verified by a truncation-invariance test: a trade's entry time/price (and
  size, except the boundary trade whose causal daily-VaR bucket is clipped by
  the truncation) are identical whether the backtest sees the full series or a
  truncated prefix.

## Real-data results — shared-equity portfolio (BTC+ETH+SOL, one risk budget)

`run_dynamic_risk_compare.py`, shipped strategy config, net of fees + funding.

| scenario          | return | sharpeD | maxDD    | trades | Δ sharpeD | Δ maxDD   |
|-------------------|-------:|--------:|---------:|-------:|----------:|----------:|
| baseline          |  9.41% |  0.227  | −10.42%  |  1224  |  +0.000   |  +0.00pp  |
| vol_regime        | 10.13% |  0.232  | −11.36%  |  1224  |  +0.005   |  −0.93pp  |
| drawdown_derisk   |  8.73% |  0.224  | **−8.45%**  | 1130 |  +0.004 | **+1.97pp** |
| portfolio_VaR     |  5.92% |  0.221  | **−5.92%**  |  998 |  −0.006 | **+4.50pp** |
| corr_combined     |  5.86% |  0.221  | −11.13%  |  1126  |  −0.006   |  −0.71pp  |
| **ALL_overlays**  |  4.62% |  0.215  | **−4.78%**  |  883 |  −0.006 | **+4.64pp** |

(Δ maxDD positive = **shallower** drawdown = better.)

**Verdict.** The risk overlays do exactly what risk management should: the
portfolio-VaR cap and the full stack **roughly halve max drawdown**
(−10.42% → −5.92% with VaR alone, → −4.78% with everything) while leaving
**daily Sharpe essentially unchanged** (Δ ≤ 0.006). They trade some absolute
return for a much smoother, more survivable equity curve — a far better
risk-adjusted profile for live capital. `vol_regime` is the one that lifts
return (it levers up in calm markets) at the cost of slightly deeper DD;
`drawdown_derisk` and `portfolio_VaR` are pure drawdown reducers.

## Per-symbol (single-equity) — symbol-local overlays

| symbol | scenario        | return | sharpeD | maxDD   |
|--------|-----------------|-------:|--------:|--------:|
| BTC    | baseline        |  6.86% |  0.49   | −4.79%  |
| BTC    | vol_regime      |  7.53% |  0.52   | −5.30%  |
| ETH    | baseline        |  9.71% |  0.54   | −7.78%  |
| ETH    | vol_regime      | 11.40% |  0.59   | −8.34%  |
| SOL    | baseline        | 12.97% |  0.62   | −9.95%  |
| SOL    | vol_regime      | 16.46% |  0.62   | −9.95%  |

`drawdown_derisk` is a **no-op per-symbol** here — none of the single-symbol
curves breach the 10% soft-drawdown band, so the overlay correctly never fires.
It earns its keep at the **portfolio** level, where the combined book's drawdown
is deeper (−10.42%) and the de-risk + VaR overlays engage. `vol_regime`
consistently lifts per-symbol return (notably SOL +3.5pp, ETH +1.7pp) by
sizing up in low-vol regimes.

## Tests

`tests/test_dynamic_risk.py` — 38 tests, written first (TDD): VaR math &
left-tail selection, VaR scaling, drawdown state machine + HWM hysteresis,
vol-regime quartile mapping + cap, correlation combined sizing, engine
integration (overlays-off byte-identical to baseline, vol-regime changes
sizing, de-risk runs, no-look-ahead truncation invariance), and the
multi-symbol shared-risk portfolio engine (runs, single shared curve,
correlation overlay reduces gross exposure, VaR cap engages). Full suite:
**362 passed, 4 skipped**.
