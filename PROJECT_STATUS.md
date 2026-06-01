# PROJECT STATUS — Crypto Perpetual-Futures Trading Engine

**As of:** 2026-05-31 · **Branch reviewed:** `main` (snapshot `af5eb7b`, post-#262) · **Release line:** `v1.0.0`
**Repo:** https://github.com/yongzhe2160cs/trading-engine

---

## Executive Summary

This is a research-grade quantitative trading system for Bybit USDT-margined linear
perpetual futures. It pairs a realistic, cost-aware backtester with a rigorous
statistical-validation pipeline, a live execution loop, and a FastAPI dashboard.
After implementing and screening five strategies on 5.4 years of real BTC/ETH/SOL
hourly data, exactly **one survived honest validation — Time-Series Momentum (TSMOM)
on the 3-major book, rebalanced daily** — and it ships behind a programmatic go/no-go
deploy gate that currently reads **PASS** (re-verified at `af5eb7b`: book Sharpe +1.12,
HAC p = 0.009, bootstrap CI [+0.33, +1.89], SOL fold t = 2.18). The code is healthy and
well-tested (1,573 test functions across 139 test files, CI green); the principal gaps to real-money
deployment are an exchange-side forward test (no testnet keys yet) and disciplined
position sizing below the backtest Sharpe (no configuration clears the Deflated Sharpe
bar).

---

## Strategy Performance

All figures are **net of realistic costs** (taker 5.5 bps, maker 2.0 bps, 5 bps
slippage, funding charged on held notional at each 8-hour settlement) and
**marked-to-market every bar**.

**Deployable config:** lookback `lb = 720` bars (30 days), vol window 336, **20%**
annualised vol target, leverage cap **1.0**, **daily** rebalance, equal capital
across BTC/ETH/SOL.

| Metric | Value | Source |
|--------|-------|--------|
| Net annualised Sharpe (book) | **+1.12** at the gate (1.0 bps/8h funding) · 1.349 at deployed config (deep-dive) | `analysis.tsmom_gate` · quant deep-dive |
| Bootstrap 95% Sharpe CI | **[+0.33, +1.89]** (excludes 0) · deep-dive [0.51, 2.16] | gate · CHANGELOG |
| Max drawdown | **−19%** (leverage-invariant — a property of the signal) | README |
| Return-level significance (Newey-West HAC) | **gate book p = 0.009** (PASS). Per-asset under stricter no-funding cost (TSMOM_SIGNIFICANCE): **SOL p = 0.032 — the only significant asset**; MAJORS borderline p = 0.055; ETH p = 0.115; BTC p = 0.446 | gate · TSMOM_SIGNIFICANCE |
| Fold-stability t-test (lb=720/SOL) | **SOL t = 2.18** (12 folds) / 2.21 (6 folds) → **PASS** — the only config passing both fold counts; **BTC fails both** (t = 1.48 / 0.95) | TSMOM_VALIDATION |
| BTC beta / Jensen alpha | ~0 beta · **+22.9 %/yr** alpha | quant deep-dive |
| Estimated CAGR (vol-targeted, ≈ Sharpe × 20% target) | **≈ 20–23 %/yr** gross of regime drag (not a headline figure) | derived |
| Return distribution | fat-tailed (kurtosis ≈ 25) | quant deep-dive |
| **Recent 12-month holdout** (no in-window fitting) | TSMOM **+6.1 %** (Sharpe 0.44, −12% DD) vs **buy & hold −35.0 %** → **+41 pt edge** | TSMOM_HOLDOUT |
| 2026 year-to-date | **Sharpe −0.26** (regime-dependent; recent trendless drag) | quant deep-dive |
| Data period | **5.4 years** of real BTC/ETH/SOL 1-hour bars (keyless Binance Vision mirror) | README |

**Overfitting audit (DSR + PBO/CSCV):** the TSMOM edge *generalises* (book PBO 0.048,
SOL 0.004), but **no configuration clears DSR > 0.95** under fat tails plus a 36-trial
selection penalty. **Practical implication: size live capital below the backtest
Sharpe.**

**The breakthrough was rebalance cadence.** Re-targeting hourly (~66× turnover/yr)
churns the book on volatility noise; rebalancing **daily** roughly doubles net Sharpe
and is what flips the whole-book verdict from "borderline" to "significant." At hourly
cadence no config passed the fold test.

**Refuted (each in its own module + findings doc):** EMA crossover (≈ zero edge),
cross-sectional momentum (dollar-neutral p = 0.17; long-only is just beta, −86% DD),
funding-rate arbitrage (mean funding ≪ round-trip cost), BTC–ETH Kalman stat-arb (pair
doesn't revert at 1h). Recurring lesson: **high-turnover strategies on 1h crypto bars
are cost-dominated.**

---

## What's Built and Working (feature inventory by module)

| Module | Files / LOC | Role & key features |
|--------|-------------|---------------------|
| `strategy/` | 16 · 3,355 | `tsmom.py` (✅ survivor: per-asset vol-targeting, equal-capital book, daily rebalance, leak-free signals); `signals.py` (EMA); refuted `xsmom`/`funding_arb`/`stat_arb`; `iv_overlay`, `indicators`, `ensemble`, `book`, regime/crisis gates, EWMA-vol forecast (all newer overlays OFF by default / additive) |
| `risk/` | 2 · 447 | `manager.py` — position sizing, portfolio heat, daily-loss limit (UTC-boundary), circuit breakers, `can_trade`, zero-equity guards |
| `backtest/` | 5 · 1,871 | `engine.py` — event-driven, cost-aware, MTM equity (≈11.5× faster `_RowView` path); `optimizer.py` — grid + purged/embargoed walk-forward |
| `analysis/` | 18 · 4,337 | `significance.py` (Newey-West HAC, bootstrap, **DSR**, **PBO/CSCV**); `edge_gate.py` + `tsmom_gate.py` (programmatic go/no-go); montecarlo, portfolio_opt (HRP/MVO/Kelly/risk-parity), sensitivity (Sobol), `dashboard_analytics`, monthly reopt |
| `live/` | 18 · 5,854 | `trader.py` (polling loop, state persistence, reconciliation, breakers, maker-first execution, fill verification); `tsmom_daemon.py` (daily-rebalance daemon, heartbeat, kill-switch); `reconcile`, `monitor`, `preflight`, `resilience` (retry/CircuitBreaker), `health` (disk/clock/state/broker/memory), `alerter`, `metrics`, `emergency_close` |
| `execution/` | 4 · 873 | `broker.py` (Bybit via ccxt, `server_time_ms`); post-only / limit-entry / TWAP / Almgren–Chriss executors; adverse-selection guards |
| `data/` | 19 · 3,468 | `csv_loader`, `fetcher` (ccxt live), `synthetic` (GBM/GARCH); keyless downloaders (Binance Vision, DVOL, funding, on-chain); quality + manifest + store with **crash-safe atomic writes** |
| `config/` | 3 · 589 | `settings.py` (single source of truth, zero hardcoded symbol literals); `profiles/` (conservative / aggressive / testnet) + `apply_profile` + `--profile`/`TRADER_PROFILE` |
| `utils/` | 4 · 364 | `logger`, `obs_log.py` (structured JSON event log → `GET /api/logs`) |
| `core/` | 5 · 1,267 | Legacy/standalone engine (only `data_manager` is on the live path); `backtest.engine` is authoritative; a parity suite guards divergence |
| `app.py` | ~1,700 | FastAPI dashboard: EMA backtest/optimize, live forward tester, TSMOM **signal / gate / backtest / benchmark / attribution / drawdowns** endpoints, live metrics (`/api/metrics/live`, Prometheus `/metrics`), `/health`, alerts, logs |
| `static/` | — | Browser dashboard UI |
| `deploy/`, `scripts/` | — | systemd units + monitoring; `deploy.sh`, `backup.sh`, `smoke_test.sh`; Docker + docker-compose (python:3.12-slim) |

**Test suite:** **1,573 test functions across 139 test files** (123 unit + 16 end-to-end;
145 `.py` files total in `tests/` incl. `conftest`/helpers), network-free, using synthetic
broker doubles for the live path.

---

## Known Defects & Limitations

| # | Severity | Issue |
|---|----------|-------|
| 1 | **HIGH** | **No DSR-significant configuration.** No config clears Deflated Sharpe > 0.95 under fat tails + 36-trial selection. The edge is real and generalises (low PBO) but the headline Sharpe is inflated by selection — **live sizing must be below backtest Sharpe.** |
| 2 | **MEDIUM** | **Regime dependence / recent weakness.** 2026-YTD Sharpe is **−0.26**; the edge concentrates in trending regimes and bleeds in chop. Crisis-gate and book-vol-target overlays exist but ship OFF by default. |
| 3 | **MEDIUM** | **No exchange-side validation.** No Bybit testnet/mainnet API keys are available, so the live path is validated only by the keyless dry-run + unit/e2e doubles — never against a real order book. Release status is "validation pending." |
| 4 | **MEDIUM** | **4 open PRs conflict with `main`** and were not merged this session: #243 (resilience retry wiring), #256 (obs on emergency-close), #233 (systemd caps), #237 (Dockerfile stage cleanup). Each needs a manual rebase. |
| 5 | **MEDIUM** | **Single-strategy concentration.** The entire deployable edge is TSMOM. 5+ alternative strategies were implemented and honestly refuted; there is no diversifying second edge. |
| 6 | LOW | **CodeQL check fails on the private repo.** GitHub code scanning requires Advanced Security, which is **not enabled** for this private repo (`code-scanning/default-setup` → 404), so the CodeQL job always errors ("Code scanning is not enabled for this repository"). This is an account/settings limitation, **not a code defect**, and CodeQL is **not** the required merge gate — the authoritative gate is `CI / Test & Quality Gates`, which is green. Either enable GHAS or scope the CodeQL workflow to push-on-`main` only. |
| 7 | LOW | **Environment can't always complete a full local `pytest` in one process.** Under the dev box's concurrent-agent load the full run can be killed (exit 144 / SIGURG). Environmental, not a code defect — the suite passes in batches, and **GitHub Actions CI is restored and green** (it is now the authoritative test signal again, as of #262). |
| 8 | LOW | **Dual engine.** `core/` is legacy/standalone (only `data_manager` used). `backtest.engine` is authoritative; a parity suite guards against divergence, but the duplication is a maintenance hazard. |
| 9 | RESOLVED | The dashboard's plotted TSMOM equity curve had regressed to start at end-of-first-bar instead of the initial capital, breaking 3 API tests — **fixed and merged** in #262 (`1415bae`): rebased to anchor at initial capital, matching the buy-and-hold line (display-only; validated metrics untouched). |

---

## Test Coverage

- **Scope:** 1,573 test functions / 139 test files (123 unit + 16 e2e). The coverage config
  (`pyproject.toml`) targets the production-critical core: `strategy`, `risk`, `backtest`, `config`.
- **Live-money modules** (`live/tsmom_daemon`, `live/trader`, `live/tsmom_trader`,
  `risk/manager`) were driven to **~100%** in dedicated QA passes, including chaos/fault
  tests for the resilience layer (retry, circuit breaker, corrupt-state recovery).
- **End-to-end:** `tests/e2e/` exercises the full pipeline (signal → risk → execution →
  reconciliation → restart recovery) with network-free broker doubles.
- **Well covered:** strategy signals & TSMOM internals, risk manager, backtest engine &
  optimizer, significance/gate math, data loaders & quality, config/profiles, API
  endpoints.
- **Lightly/un-tested (by design):** one-off research scripts under `analysis/research/`
  and exploratory `run_*.py` CLI wrappers (thin shells over tested library code);
  legacy `core/` beyond `data_manager`.
- **`test_ml_model.py` is environment-blocked, not failing:** it `importorskip`s
  `lightgbm`, which hangs on import in the main Python 3.14 venv (binary
  incompatibility — the ML path needs the separate `.venv-ml` on Python 3.11).
  In a clean environment it skips cleanly. The underlying ML signal was refuted
  anyway, so this is optional.
- **Measurement caveat:** a fresh end-to-end local `coverage` percentage is unreliable on
  the dev machine because the full suite can be killed under concurrent-agent load (defect #7).
  Validation this session was done by running all 145 files in per-batch pytest invocations:
  every batch passed (the previously-timed-out batches re-ran clean: 284 passed) except
  (a) the 3 API tests, now fixed and re-verified green, and (b) `test_ml_model.py`,
  environment-blocked as above. GitHub Actions CI (`Test & Quality Gates`) is the
  authoritative remote signal.

---

## Architecture Overview

```
Data            Strategy           Backtest + Validation        Live + Risk          Interfaces
────            ────────           ─────────────────────        ───────────          ──────────
download_* ─┐   indicators         engine.py (costs, MTM)        risk/manager         app.py (FastAPI)
csv_loader  ├─► tsmom ✅      ───►  optimizer (walk-forward) ─►   execution/broker ─►  static/ dashboard
fetcher     │   signals/xsmom/      significance (HAC, DSR,       live/trader          run_*.py CLIs
synthetic  ─┘   funding_arb/...     PBO) → edge_gate/tsmom_gate   live/tsmom_daemon
```

- **Data layer** ingests real OHLCV (keyless Binance Vision mirror, gitignored cache),
  live ccxt fetches, or synthetic GBM/GARCH series; all cache writers are crash-safe.
- **Strategy layer** turns price frames into vol-targeted positions; TSMOM is the
  validated survivor, the rest are kept as falsified baselines.
- **Backtest + validation** is the heart: an event-driven cost-aware engine feeds a
  significance pipeline (HAC, bootstrap, DSR, PBO) and a programmatic deploy gate that
  decides go/no-go — strategies ship only if they clear the bar.
- **Live + risk** executes the gated book on Bybit with state persistence, startup
  reconciliation, circuit breakers, maker-first execution, and a daily-rebalance daemon.
- **Interfaces** expose everything through a FastAPI dashboard, a REST API, and a large
  family of `run_*.py` research scripts.

See `ARCHITECTURE.md`, `STRATEGY.md`, and `ENGINE_PARITY.md` for the full treatment.

---

## Future Work — Priority Order

1. **Get exchange-side validation.** Provision Bybit **testnet** keys and run a real
   forward test through `live/tsmom_daemon.py` (the release gate's outstanding blocker).
2. **Resolve & merge the 4 conflicting PRs** (#243 resilience, #256 obs, #233 systemd,
   #237 Dockerfile) — rebase each onto `main` and verify.
3. **Codify conservative live sizing** below backtest Sharpe (DSR caution); launch on the
   `conservative` profile and scale up only on realised performance.
4. **Regime monitoring.** TSMOM is weak in 2026 YTD — evaluate enabling the
   (currently OFF) crisis gate / book-vol-target overlays with their own validation.
5. **Stabilise the dev/CI environment.** GitHub Actions CI is **restored and green** (the
   real gate is `CI / Test & Quality Gates`); remaining work is to disable the runaway
   agent fleet that thrashes the shared checkout, and to either enable GHAS or scope the
   CodeQL workflow so it stops red-flagging the private repo (defect #6).
6. **Diversify the edge.** Work the specced-but-unimplemented studies in
   `docs/next_improvements.md` (Items + studies A–L, each with a falsification bar) to find
   a second, decorrelated strategy.
7. **Retire the legacy `core/` engine** once `data_manager` is the only remaining
   dependency, removing the dual-engine maintenance burden.

---

## How to Run

```bash
# 0. Environment
python3 -m venv .venv && source .venv/bin/activate
make install                      # pip install -r requirements.txt
cp .env.example .env              # fill in Bybit keys only when going live

# 1. Dry-run the live loop end-to-end — no API key, synthetic data
make dryrun                       # or: python run_dryrun.py --days 90 --equity 10000

# 2. Backtest
make backtest                     # EMA baseline
python run_tsmom_portfolio.py     # the validated 3-major TSMOM book
python -m analysis.tsmom_gate     # the programmatic deploy go/no-go

# 3. Tests  (run in batches if the box is under load — see defect #7)
make test                         # python -m pytest -q

# 4. Dashboard
make dashboard                    # uvicorn app:app on :8080  → http://localhost:8080

# 5. Live (only after a successful testnet forward test)
cp .env.example .env && $EDITOR .env       # BYBIT_API_KEY/SECRET, TESTNET=true
python run_tsmom_daemon.py --profile testnet
```

Quick start in one line: **`make install && make dryrun`**.

---

## Deployment Readiness

**In place:** Docker + docker-compose (python:3.12-slim), systemd units
(`deploy/systemd/`), `scripts/deploy.sh` / `backup.sh` / `smoke_test.sh`, a `/health`
endpoint, live metrics + Prometheus export, structured JSON logging, config profiles,
circuit breakers, a kill-switch file, startup reconciliation, and the resilience/health
layer. The deploy gate reads **PASS** on the validated config (book Sharpe +1.12, HAC
p = 0.009, bootstrap Sharpe CI [+0.33, +1.89] excludes 0, SOL fold t = 2.18; last
re-verified at `af5eb7b` via `python -m analysis.tsmom_gate`).

**Required before real money:**

1. **Testnet forward test** with real Bybit keys — the one hard blocker (defect #3).
2. **Conservative sizing** — start well below the backtest Sharpe given no DSR-clearing
   config (defect #1); use the `conservative` profile.
3. **Alerting wired** — set `ALERT_WEBHOOK_URL` / `NTFY_TOPIC` / Telegram so breakers and
   drawdowns page a human.
4. **Kill-switch & reconciliation drill** — verify the kill-switch file halts the daemon
   and that startup reconciliation matches exchange state, on testnet, before mainnet.
5. **Capital & risk caps reviewed** — gross-exposure hard cap, daily-loss limit, and
   leverage cap confirmed against the account size.
6. **CI is restored** — every change is now gated remotely by `Test & Quality Gates`
   (the CodeQL job is non-blocking; see defect #6).

**Verdict:** infrastructure-ready and statistically gated, but **not yet cleared for
real money** until the testnet forward test and conservative-sizing discipline are in
place.
