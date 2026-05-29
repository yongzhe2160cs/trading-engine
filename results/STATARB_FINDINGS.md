# BTC-ETH Statistical Arbitrage (Kalman) — Real-Data Findings

Strategy: a pure-numpy Kalman filter estimates a slowly-drifting hedge ratio
beta_t and intercept alpha_t for log(ETH) = beta_t·log(BTC) + alpha_t + eps_t,
fully causally (estimate at t uses data ≤ t). The one-step prediction error
(innovation) is z-scored over a rolling window; |z| ≥ entry_z opens a dollar-
neutral position (short ETH / long beta·BTC when z high, reverse when low),
closed on |z| ≤ exit_z or a hard |z| ≥ stop_z. Costs are charged on both legs'
turnover each time the position changes.

Key design point: `delta` (coefficient-drift speed) is small (1e-6) so the hedge
ratio drifts slowly and the mean-reverting spread stays in the innovation rather
than being absorbed by a fast-drifting intercept.

Data: BTC & ETH 1h closes, 2021-01-01 → 2026-05-29, 47,381 aligned bars (inner
join). Chronological 70/30 IS/OOS split, fixed configs (no per-fold tuning).
Benchmark = 0 (market-neutral book, so any positive return would be spread alpha,
not market beta). Costs: 5.5 bps fee + 2.0 bps slippage per leg per fill.

Reproduce: `python3 run_statarb_compare.py --dir data/cache`

## Results (net of costs) — actual run output

| config     | slice | ret    | Sharpe | maxDD  | expo | trades |
|------------|-------|--------|--------|--------|------|--------|
| z 2.0/0.5  | IS    | −95.9% | −5.39  | −96.4% | 15%  | 1056   |
| z 2.0/0.5  | OOS   | −77.6% | −6.35  | −78.2% | 14%  | 446    |
| z 2.5/0.5  | IS    | −84.1% | −4.48  | −86.4% |  9%  | 652    |
| z 2.5/0.5  | OOS   | −70.7% | −8.88  | −71.0% |  9%  | 278    |
| z 1.5/0.25 | IS    | −99.2% | −4.16  | −99.2% | 31%  | 1581   |
| z 1.5/0.25 | OOS   | −90.0% | −5.39  | −90.3% | 29%  | 649    |
| z 2.0/0.0  | IS    | −84.1% | −0.73  | −89.9% | 97%  | 168    |
| z 2.0/0.0  | OOS   | −50.0% | −0.58  | −64.3% | 97%  | 69     |

## Verdict — REFUTED on real 1h data

**Every configuration loses money, in-sample and out-of-sample, with deeply
negative Sharpes (−0.6 to −8.9) and 50–90% drawdowns.** There is no edge here on
1h bars; the strategy is strictly cost-dominated.

The mechanism is the same arithmetic that sank the funding-arb screen: the book
rebalances a *two-leg* position every time the z-score wiggles across a
threshold, paying ~7.5 bps × 2 legs each rebalance. The aggressive configs trade
500–1500+ times and the per-trade spread reversion captured on 1h bars is far
smaller than the round-trip friction, so turnover grinds the equity to near zero
(z 1.5/0.25: −99% IS). The widest, lowest-turnover config (z 2.0/0.0, which holds
continuously at 97% exposure with only 69–168 "trades") loses the least — −0.6
Sharpe — but still loses, because at that setting the position is essentially
always-on directional exposure to the residual, not a clean reversion harvest.

Notably the Kalman filter and z-score machinery work correctly (verified on
synthetic cointegrated data, where the strategy is profitable before costs — see
`tests/test_stat_arb.py`). The failure is economic, not a bug: **real BTC-ETH at
1h frequency does not mean-revert fast enough to beat two-leg transaction costs.**

## What would be needed to revisit

- **Finer frequency** (1m/5m) where the spread may revert within the cost budget
  — but that raises execution/infra demands sharply.
- **A cointegration gate**: only trade when the pair is *currently* statistically
  cointegrated (e.g. rolling ADF/Johansen), sitting flat otherwise. The 5.4-year
  window almost certainly contains long non-cointegrated stretches that the
  always-on filter traded straight through.
- **Lower per-trade cost** (maker rebates, fewer rebalances via wider hysteresis
  bands or a no-trade zone around the hedge).

Until one of those is in place, treat BTC-ETH 1h Kalman stat-arb as **refuted on
real data** — a genuine negative result, in the same family as the EMA-cross and
funding-arb refutations.

## Caveats

- Costs/Sharpe here are if anything *optimistic*: the model fills both legs at the
  close and ignores short-leg borrow, yet still loses — so the real result is no
  better than shown.
- delta, z_window, and thresholds were chosen for robust synthetic behaviour, not
  tuned on the real pair (deliberately, to avoid overfitting a losing strategy
  into a falsely positive backtest).
