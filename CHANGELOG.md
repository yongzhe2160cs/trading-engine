# Changelog

All notable changes to this project are documented here. This project adheres to
[Semantic Versioning](https://semver.org/).

## [v0.2.0] — 2026-05-31

Deployment-infrastructure release. No strategy, risk, or execution logic changed at
the tagged commit (`9502c51`), so the deploy gate remains **PASS** — re-verified on
that commit: book Sharpe +1.12, HAC p=0.009, bootstrap 95% Sharpe CI [+0.33, +1.89];
SOL across-fold t=2.18. This release packages the engine for production hosting and
hardens the test surface around the live-money paths.

### DevOps / deployment

- Production **Docker image** + **docker-compose** orchestration for the live daemon
  and dashboard (#142). Image must use `python:3.12-slim`; `settings.py` creates dirs
  at import, so the container runs as a non-root user with the data/log dirs chowned.

### Quality — test coverage

Expanded coverage on the live-money and engine modules, all to ~100%:

- Backtest engine short-side & signal-flip exit branches (#132).
- Emergency-close failure paths & CLI (#134).
- Health-monitor run loop, CLI & edge checks (#135).
- PaperBroker short-TP, guards & public price source (#137).
- Preflight failure branches & heartbeat malformed-timestamp handling (#138).
- Reconcile & alerter coverage to 100% (#139).

## [v0.1.0] — 2026-05-30

First tagged release. The engine has a converged, gate-validated TSMOM edge and a
complete live-execution daemon hardened for real-money deployment on Bybit perps.

### Deploy gate — PASS

The `analysis.tsmom_gate` go/no-go clears both significance bars on the deployable
config (lb=720, daily rebalance, leverage cap 1.0, 3 majors, net of 1.0 bps/8h funding):

- **Return-level (book):** Sharpe +1.14, HAC (Newey-West) p=0.008, bootstrap 95% Sharpe CI [+0.35, +1.94] — excludes 0.
- **Fold robustness (SOL):** across-fold t=2.18 (bar |t| ≥ 2).

### Live execution

- TSMOM daily-rebalance daemon with circuit breakers, startup reconciliation, and
  cross-restart state persistence over the one-shot `TsmomTrader`.
- Maker-first execution on the rebalance path with post-execution fill verification
  against target.
- Hard gross-exposure cap on the TSMOM book.
- Intra-day risk monitor between rebalances; standalone health monitor for the daemon.
- Heartbeat beaten on every poll chunk while sleeping (no false liveness failures).
- Portfolio optimisation + dynamic-risk overlays (VaR, drawdown de-risk, vol-regime,
  correlation sizing) wired into TSMOM sizing.
- Live metrics & realised-funding tracking (SQLite equity/PnL/funding time-series,
  Prometheus `/metrics`, `/api/metrics/live`).

### Execution & cost modelling

- Post-only / limit-entry optimisation: `CostModel`, `PostOnlyExecutor`, wired into
  both the backtest engine and the live trader (default off).

### Performance

- ~11.5× backtest speedup: numpy-backed `_RowView` replaces per-bar `df.iloc[i]`
  Series in both `run_backtest` and `run_portfolio_backtest`.
- Vectorised adaptive SL/TP multipliers.

### Quality & infrastructure

- Dual-engine parity suite guarding `core/` vs `backtest.engine` divergence.
- Live-money modules (daemon, risk manager, TSMOM trader, live trader) driven to
  ~100% test coverage; engine pure helpers covered.
- mypy coverage expanded across core files; ruff + black clean.

[v0.2.0]: https://github.com/yongzhe2160cs/trading-engine/releases/tag/v0.2.0
[v0.1.0]: https://github.com/yongzhe2160cs/trading-engine/releases/tag/v0.1.0
