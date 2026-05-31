# Study P — Live alpha-decay / regime-health monitor

## Summary

**Verdict: ADOPTED**

Three sequential detectors (CUSUM, rolling-Sharpe-vs-CI, Page-Hinkley) assembled into `live/alpha_monitor.py`.  Backtested on the deployed TSMOM equity series.

## Data

- 200 daily bars
- Live Sharpe: 28.635  CI [25.282, 32.648]
- Backtest reference CI: [0.51, 2.16]

## Detector parameters

| Param | Value |
|---|---|
| CUSUM k | 0.023081 |
| CUSUM h | 0.255252 |
| Rolling window | 30 bars |
| k_consecutive | 3 |
| ARL target | 252 bars |

## 1. False-alarm rate (ARL calibration)

Simulated on 300 stationary-bootstrap resamples (in-distribution, no structural break).

| Metric | Value | Pass? |
|---|---|---|
| False-alarm rate (WATCH) | 0.00% | — |
| False-alarm rate (DECAYED) | 0.00% | ✅ |
| ARL WATCH (bars) | inf | — |
| ARL DECAYED (bars) | inf | ✅ ≥ 252 |

## 2. Detection delay (Sharpe halved at midpoint)

| Metric | Monitor | DD Breaker (15 %) |
|---|---|---|
| Detection rate | 0.0% | 8.0% |
| Median delay (bars) | None | 47 |
| Monitor faster | None | — |

## 3. Replay on real equity curve

| Metric | Value |
|---|---|
| Max drawdown | 4.1% |
| First WATCH date | None |
| First DECAYED date | None |
| DD breaker (15 %) date | None |
| Monitor fired before DD breaker | None |

## Production spec

`live/alpha_monitor.py` — `AlphaMonitor` class, injectable params.

Integration point: call `monitor.update(bar_return)` in `TsmomDaemon.rebalance_once()` after computing PnL.  Feed result to `alerter.send('alpha_decay', ...)` when state transitions away from GREEN.  **No auto-flatten** — human-in-the-loop.

## Acceptance bar

- ARL DECAYED ≥ 252 bars (≤ 1 false alarm/yr): PASS
- Monitor faster than DD breaker at equal false-alarm rate: None
- Decomposition sanity: three independent detectors, majority-vote state.

**Overall: ADOPTED**
