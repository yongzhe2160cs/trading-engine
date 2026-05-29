# TSMOM (Time-Series Momentum) — Real-Data Findings

> **UPDATE — read `TSMOM_VALIDATION.md` first.** The single 70/30 split below
> shows ETH OOS Sharpe ~1.2, but a rolling 6-fold walk-forward does NOT clear
> the project's |t|>=2 significance gate (ETH lb=720: mean fold Sharpe +0.62,
> t=0.99). The per-config numbers here are correct; the "deploy on ETH" call is
> downgraded to **promising but unproven — do not deploy real size yet.**


Strategy: Moskowitz, Ooi, Pedersen (2012). Direction = sign of trailing N-bar
return; position sized by inverse realised volatility (vol-targeting), leverage
capped at 2.0. Leak-free: the position decided at the close of bar *t* is applied
to the *t→t+1* return. Costs = (taker fee + slippage) × turnover per bar.

Data: BTC/ETH/SOL 1h, 2021-01-01 → 2026-05-29 (47,381 bars). Chronological
70/30 IS/OOS split, fixed configs (no per-fold tuning → no overfitting).
Costs: 5.5 bps fee + 5.0 bps slippage per unit turnover.
OOS window = 2024-10-14 → 2026-05-29.

Reproduce: `python3 run_tsmom_compare.py --dir data/cache`

## Results (net of costs) — actual run output

| Symbol | Config        | IS Sharpe | OOS Sharpe | IS ret  | OOS ret | OOS maxDD | B&H OOS |
|--------|---------------|-----------|------------|---------|---------|-----------|---------|
| BTC    | lb=336 vw=336 | -0.31     | -0.21      | -28.0%  | -9.7%   | -38.4%    | +13.1%  |
| BTC    | lb=720 vw=336 | 0.68      | **-0.86**  | +56.4%  | -26.5%  | -35.0%    | +13.1%  |
| ETH    | lb=336 vw=336 | 0.41      | **1.22**   | +27.1%  | +44.7%  | -20.5%    | -21.7%  |
| ETH    | lb=720 vw=336 | 0.74      | **1.05**   | +64.1%  | +35.4%  | -24.7%    | -21.7%  |
| SOL    | lb=336 vw=336 | 0.73      | 0.02       | +62.7%  | -2.8%   | -19.6%    | -46.5%  |
| SOL    | lb=720 vw=336 | 1.55      | -0.56      | +208.9% | -19.2%  | -26.6%    | -46.5%  |

Short lookbacks (lb=24, vw=72) are **catastrophic on every symbol** — turnover
~0.05–0.11/bar means costs eat everything (BTC OOS -83%, ETH -71%, SOL -63%).
Long lookbacks cut turnover ~5–10× and are the only viable regime.

## Verdict

**The edge is real but concentrated in ETH — not BTC, not SOL.** This is an
honest, surprising result and the opposite of what one might assume.

- **ETH is the standout and clearly generalises.** At lb=336 the **OOS Sharpe is
  1.22** with **+44.7% return while buy-&-hold lost 21.7%** over the same window
  — a ~66pt gap that is pure timing edge, not market beta. Crucially the **OOS
  Sharpe EXCEEDS the IS Sharpe** (1.22 vs 0.41; 1.05 vs 0.74 at lb=720), the
  signature of a robust signal rather than an overfit one. Both long lookbacks
  agree. **This is a deployable edge.**

- **BTC does NOT generalise.** Every long-lookback config is OOS-negative
  (lb=336: -0.21; lb=720: -0.86 despite a healthy +0.68 IS). The lb=720 IS→OOS
  flip is a textbook overfit warning. **Exclude BTC.**

- **SOL does NOT generalise.** Strong IS (up to 1.55 Sharpe) collapses OOS
  (0.02 / -0.56). The IS numbers are the 2021–22 parabola (B&H IS +9818%), not a
  repeatable edge. **Exclude SOL.**

**Recommendation: deploy TSMOM on ETH only, lookback 336–720 bars, vol-target
20%, leverage cap 2.0. Treat BTC/SOL TSMOM as refuted on this data.**

A single-asset edge is thin evidence — before any capital, re-validate ETH on a
rolling multi-fold walk-forward (not just one 70/30 split) and run the
`analysis/edge_gate.py` significance check on the per-trade/per-bar returns.

## Caveats

This vectorised backtest is a *strategy-edge screen*, not a P&L promise. It does
not model the live engine's per-trade risk sizing, funding settlement, partial
fills, or the fact that ~97% exposure with leverage implies real margin/
liquidation risk. Next step: fold the ETH TSMOM direction into
`backtest/engine.py` as an entry signal for execution realism, and size via
`RiskParams` rather than raw vol-target weight.
