# Changelog

All notable changes to this project are documented here. This project adheres to
[Semantic Versioning](https://semver.org/).

## [v0.3.0] — 2026-05-31

Strategy-architecture, validation-rigor and data-pipeline-reliability release on top
of [v0.2.0]. **The deployable config and its code path are unchanged** — every new
strategy capability ships OFF by default and additive, so the deploy gate remains
**PASS**, re-verified on the release commit (`efdb847`): book Sharpe +1.12, HAC
(Newey-West) p=0.009, bootstrap 95% Sharpe CI [+0.33, +1.89] (excludes 0); SOL
across-fold t=2.18. The tagged commit adds only this CHANGELOG entry and the version
string on top of `efdb847`, so it introduces no code change over the gated tree.

### Strategy architecture v2 (all OFF by default / additive)

- **HRP allocator + signal ensemble + Almgren–Chriss execution** scaffolding over the
  TSMOM sleeves, with design docs (#168).
- **Regime crisis gate** that de-risks the book in crisis regimes, grounded in the R3
  refutation rather than fitted (#176).
- **Book-level forward vol targeting** over the aggregate book (#178).
- **Config profiles** — `conservative` / `aggressive` / `testnet` with `apply_profile`,
  a zero-arg `validate_config`, a `--profile` flag and `TRADER_PROFILE` env (#177).

### Validation rigor

- **Deflated Sharpe (DSR) + Probability of Backtest Overfitting (PBO)** audit: the
  TSMOM edge generalises (book PBO 0.048, SOL 0.004) but no config clears DSR > 0.95
  under fat tails + 36-trial selection → size live below backtest Sharpe (#162).
- **Purged / embargoed walk-forward** validation to remove IS/OOS leakage (#183).
- **Execution adverse-selection guards** on the live fill path (#181).

### Resilience / fault tolerance

- `live/resilience.py` (`retry_call`, `CircuitBreaker`, response validators) and
  `live/health.py` `HealthChecker` (disk / clock / state / broker / memory), with a
  broker `server_time_ms` and a chaos test-suite (#173).

### Data-pipeline reliability

- Data **quality + manifest + store** layer (#149) and **incremental backfill** (#152).
- **Crash-safe atomic writes** across every cache writer — store/loader (#188),
  `download_binance` (#194), auxiliary downloaders (#196), and `data.fetcher` +
  `core.data_manager` (#210).
- Loader `validate=` path (#189), auxiliary-data quality checks (#190), a refresh
  runner (#191) with a `--parquet` option (#209), and csv_loader ↔ `OhlcvStore` read
  parity (#205).
- **Non-blocking CI data freshness & quality check** (#193).

### Security

- Environment-variable **injection guard** (#165).
- Reconcile **unknown-position guard** — refuse to act on positions the engine did not
  open (#175).

### Bug fixes

- **Roll the daily-loss baseline on UTC midnight, not local time** (#170).
- Backtest candle / gap-fill error handling (#159, #169).
- Circuit-breaker fail-open `ZeroDivisionError` guarded on zero equity (#147).

### DevOps

- Monitoring stack (#163); backup script + systemd timer (#161, #166); container image
  **publish** workflow (#171); **Trivy** image scan (#184), **hadolint** (#172),
  **shellcheck** (#180) and a compose **smoke** test (#182); compose hardening +
  override + OCI labels (#158, #179, #186, #187); least-privilege `GITHUB_TOKEN` with
  ref-scoped concurrency across workflows (#214).

### Docs

- Operator / developer guide set — signal, risk, deployment, FAQ, contributing (#155);
  ops / CI-CD / data-pipeline docs (#192); docstring cleanup (#164).

### Quality — test coverage

- End-to-end integration suite: network-free full-pipeline tests with broker doubles
  (#151).
- Broad coverage drive toward ~100% across the analysis, launcher, strategy, IV-overlay,
  edge-gate, benchmark and dashboard-analytics modules (#136, #140, #145, #150, #160,
  #169, #195, #197–#208), including CLI `main()` coverage for both the release gate and
  the edge gate (#203, #204).

### Performance

- Single annualization constant shared across the metrics surface (#185).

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

[v0.3.0]: https://github.com/yongzhe2160cs/trading-engine/releases/tag/v0.3.0
[v0.2.0]: https://github.com/yongzhe2160cs/trading-engine/releases/tag/v0.2.0
[v0.1.0]: https://github.com/yongzhe2160cs/trading-engine/releases/tag/v0.1.0
