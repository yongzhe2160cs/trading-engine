# Crypto Perpetual-Futures Trading Engine

**Version:** `v0.1.0` · see [CHANGELOG.md](CHANGELOG.md) · deploy with [DEPLOYMENT.md](DEPLOYMENT.md)

A research-grade quantitative trading system for crypto perpetual futures on
**Bybit** (USDT-margined linear perps). It pairs a realistic, cost-aware
backtester with a rigorous statistical-validation pipeline, a live execution
loop, and a web dashboard.

The headline result of all that machinery is deliberately small and honest:

> **One strategy survived validation — Time-Series Momentum (TSMOM) on the
> BTC/ETH/SOL book, rebalanced daily.** Four other strategies (EMA crossover,
> cross-sectional momentum, funding-rate arbitrage, and BTC–ETH statistical
> arbitrage) were implemented, screened on the same real data, and **honestly
> refuted.** Everything here is built to tell the difference between a real edge
> and an overfit one.

| Document | What's in it |
|----------|--------------|
| **README.md** (this file) | Overview, results, quick start, all scripts |
| [ARCHITECTURE.md](ARCHITECTURE.md) | System design, module responsibilities, data flow |
| [STRATEGY.md](STRATEGY.md) | TSMOM in plain English + math, the validation methodology, what was refuted |
| [API.md](API.md) | Dashboard REST endpoint reference |
| [DEPLOYMENT.md](DEPLOYMENT.md) | Run it 24/7 on a VM: Docker Compose / systemd, deploy script, health checks |
| [RUNBOOK.md](RUNBOOK.md) | Operations: deploy, monitor, drawdown response, kill, monthly reopt |
| [LIVE_CHECKLIST.md](LIVE_CHECKLIST.md) | Pre-launch go/no-go gate (read before going live) |

---

## What it does

- **Backtests with real costs.** Every fill pays Bybit-realistic fees (taker
  5.5 bps / maker 2.0 bps), funding is charged on held notional at each 8h
  settlement, and equity is marked-to-market every bar so drawdown reflects
  open-position risk — not just realised closes.
- **Validates instead of curve-fits.** A strategy doesn't ship because it looks
  good on one split. It ships only if it clears a programmatic gate:
  Newey-West (HAC) return-level significance **and** a fold-stability t-test,
  net of funding. (`analysis/edge_gate.py`, `analysis/tsmom_gate.py`.)
- **Trades live.** A polling live loop (`live/trader.py`) executes on Bybit with
  position-state persistence, exchange reconciliation, circuit breakers, and
  optional Telegram alerts. The validated TSMOM book runs unattended through
  `live/tsmom_daemon.py` — a daily-rebalance daemon that persists the RiskManager
  references and halt flag, reconciles on startup, gates every rebalance behind
  the breakers and a kill-switch file, and keeps a liveness heartbeat fresh even
  while sleeping between daily windows.
- **Surfaces it on a dashboard.** A FastAPI app (`app.py`) exposes EMA
  backtest/optimize, a live forward tester, and a **TSMOM Signal** tab showing
  today's target positions, the historical book equity curve, and the live
  deploy-gate verdict.

---

## Validated results — TSMOM (the survivor)

All numbers are **net of realistic costs and conservative funding**, on **5.4
years of real BTC/ETH/SOL 1-hour data** pulled from the keyless Binance Vision
mirror. See [STRATEGY.md](STRATEGY.md) and `results/TSMOM_*_FINDINGS.md` for the
full derivation.

**Deployable config:** lookback `lb=720` bars (30 days), 20% annualised vol
target, leverage cap `1.0`, **daily** rebalance, equal capital across the 3
majors.

| Test | Result |
|------|--------|
| 3-major book, return-level (Newey-West HAC) | **p = 0.008** — significant; bootstrap Sharpe CI excludes 0 |
| Per-asset return-level | ETH p = 0.015, SOL p = 0.007 (BTC the laggard) |
| Fold-stability t-test (12 folds) | SOL t = 2.18, BTC t = 2.02 — **PASS** |
| Net annualised Sharpe (book) | ≈ 1.15 |
| Max drawdown | **−19%** (leverage-invariant — a property of the signal) |
| Recent 12-month holdout (no in-window fitting) | **TSMOM +6.1%** (Sharpe 0.44, −12% DD) vs **buy & hold −35.0%** → +41 pt edge |

**The breakthrough was rebalance cadence.** The original screen re-targeted the
vol-scaled position *every hour* (~66× turnover/yr), churning the book on
volatility noise. Rebalancing **daily** — the only economically sane choice for
a live desk — roughly *doubles* net Sharpe and is what flips the verdict from
"borderline" to "significant on the whole book." At hourly cadence, *no* config
passed the fold test.

**What was refuted** (each in its own module + findings doc):

| Strategy | Module | Verdict |
|----------|--------|---------|
| **TSMOM** | `strategy/tsmom.py` | ✅ **Survivor** — book HAC p = 0.008, −19% DD |
| EMA crossover (original) | `strategy/signals.py` | ❌ ~Zero edge — under-participates, fails `edge_gate` |
| Cross-sectional momentum (XSMOM) | `strategy/xsmom.py` | ❌ Refuted — dollar-neutral insignificant (p = 0.17); long-only is just beta, −86% DD |
| Funding-rate arb | `strategy/funding_arb.py` | ❌ Refuted — mean funding ≪ round-trip cost |
| BTC–ETH Kalman stat-arb | `strategy/stat_arb.py` | ❌ Refuted — pair doesn't revert fast enough at 1h |

The recurring lesson: **high-turnover strategies on 1h crypto bars are
cost-dominated.** The one survivor is directional and only becomes significant
once turnover is cut to a realistic daily rebalance. Richer data (implied vol,
funding-as-sentiment, on-chain) adds at most a small, non-additive tilt — see
[`NEW_DATA_SOURCES_FINDINGS.md`](NEW_DATA_SOURCES_FINDINGS.md).

---

## Architecture at a glance

```mermaid
flowchart TD
    subgraph Data["Data layer"]
        DL["download_binance / download_dvol /\ndownload_funding* / download_onchain"]
        CACHE[("data/cache/*.csv\n(real OHLCV, gitignored)")]
        CSV["csv_loader.py"]
        FETCH["fetcher.py (CCXT, live)"]
        SYN["synthetic.py (GBM / GARCH)"]
        DL --> CACHE --> CSV
    end

    subgraph Strategy["Strategy layer"]
        IND["indicators.py"]
        SIG["signals.py (EMA cross)"]
        TSMOM["tsmom.py ✅ survivor"]
        OTHERS["xsmom / funding_arb /\nstat_arb / iv_overlay"]
    end

    subgraph Eval["Backtest + validation"]
        ENGINE["backtest/engine.py\n(event-driven, costs, MTM)"]
        OPT["backtest/optimizer.py\n(grid + walk-forward)"]
        SIGNIF["analysis/significance.py (HAC, bootstrap)"]
        GATE["analysis/edge_gate.py\nanalysis/tsmom_gate.py\n(go / no-go)"]
        REPORT["analysis/report, montecarlo,\nportfolio, sensitivity"]
    end

    subgraph Live["Live + risk"]
        RISK["risk/manager.py\n(sizing, heat, breakers)"]
        BROKER["execution/broker.py (Bybit)"]
        TRADER["live/trader.py + state.py"]
    end

    subgraph UI["Interfaces"]
        APP["app.py (FastAPI)"]
        STATIC["static/ dashboard"]
        RUNS["run_*.py scripts"]
    end

    CSV --> ENGINE
    FETCH --> ENGINE
    SYN --> ENGINE
    CSV --> TSMOM
    IND --> SIG --> ENGINE
    TSMOM --> SIGNIF --> GATE
    ENGINE --> OPT
    ENGINE --> REPORT
    RISK --> ENGINE
    RISK --> TRADER
    BROKER --> TRADER
    SIG --> TRADER
    GATE --> APP
    TSMOM --> APP
    APP --> STATIC
    RUNS --> ENGINE
    RUNS --> TSMOM
```

Full detail in [ARCHITECTURE.md](ARCHITECTURE.md).

---

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # API keys only needed for live / CCXT fetch
```

### 1. Get real data (keyless, no API key)

```bash
python -m data.download_binance --symbols BTCUSDT ETHUSDT SOLUSDT --start 2021-01-01
# → data/cache/{BTC,ETH,SOL}_USDT_USDT_1h.csv  (gitignored, reproducible)

# Keep the cache fresh later without a full re-download — resumes from the last
# cached bar and back-fills internal gaps only:
python -m data.backfill --symbols BTCUSDT ETHUSDT SOLUSDT --interval 1h
```

### 2. See the validated TSMOM result

```bash
python run_tsmom_significance.py --funding_bps 1.0      # HAC + bootstrap on the book
python run_tsmom_holdout.py                             # recent-N-month holdout vs buy&hold
python -m analysis.tsmom_gate                           # programmatic deploy gate (exit 0 = PASS)
python run_tsmom_signal.py --equity 10000               # today's target positions per leg
```

### 3. Run the dashboard

```bash
pip install fastapi "uvicorn[standard]"
python -m uvicorn app:app --host 127.0.0.1 --port 8080
# open http://localhost:8080 → "TSMOM Signal" tab
```

### 4. (Optional) explore the EMA engine on real data

```bash
python run_backtest_csv.py --dir data/cache \
  --symbols BTC/USDT:USDT ETH/USDT:USDT SOL/USDT:USDT --mc 1000
python run_real_compare.py --dir data/cache            # chronological IS/OOS, fixed configs
```

### 5. Forward test, then go live (read [LIVE_CHECKLIST.md](LIVE_CHECKLIST.md) first)

```bash
python run_forward_test.py --duration-hours 48         # Bybit testnet
# set TESTNET=false in .env, pass the checklist, then:
python run_live.py
```

---

## Cost realism — read before trusting any number

The backtester models the costs a live Bybit account actually pays:

- **Fees** — taker 5.5 bps on entries and market exits (SL / signal / EOD);
  maker 2.0 bps on resting take-profit limit exits.
- **Funding** — charged on notional at 00:00 / 08:00 / 16:00 UTC for each window
  held (≈ 1 bp/8h, conservative two-sided drag). Crucial for a near-always-in
  book like TSMOM; the original turnover-only screen missed it.
- **Mark-to-market equity** — equity is sampled every bar, so reported drawdown
  reflects open-position risk.

**Use `sharpe_daily`, not `sharpe`.** The per-trade Sharpe annualises by
√(trades/yr) and overstates ~6× because a selective strategy is only ~2–3% in
the market. `metrics()` reports both; `sharpe_daily` (calendar daily returns,
√365) is the comparable number.

> ⚠️ Synthetic data cannot validate genuine alpha (a trend strategy can't have
> edge on a random walk). Measure real edge on real history via
> `run_backtest_csv.py` / the TSMOM runners. Do not tune parameters to synthetic
> results — that is overfitting, and this project's own findings warn against it
> repeatedly.

### Execution-realism layer (opt-in)

Beyond the always-on costs above, `run_backtest(..., realism=RealismParams(...))`
adds four microstructure effects that matter for larger books and high leverage.
All are **OFF by default** — pass a `RealismParams` to enable them (see
`backtest/engine.py`):

- **Market impact** — square-root law `impact = coef·√(size/bar_volume)` adds
  adverse slippage to market (taker) fills scaled by the order's share of each
  bar's volume. Negligible at $10k sizing, material for large books.
- **Partial fills** — a bar absorbs at most `max_vol_fraction · bar_volume`; the
  remainder is carried (VWAP entry) for up to `max_fill_bars` bars then cancelled.
  `Trade.fill_bars` / `requested_size` record the shortfall.
- **Overnight gap risk** — a close→open move beyond `gap_threshold` (default 2%)
  that gaps through a stop or liquidation level fills at the (worse) open, and the
  trade is flagged `Trade.gap_risk`.
- **Liquidation** — at leverage > 1, a position is force-closed at its
  isolated-margin liq price when the bar trades through it before the stop.
  `Trade.liquidated` / `exit_reason="liquidation"` record the event.

`run_realism_compare.py` runs the shipped strategy on real BTC/ETH/SOL with the
full layer on vs. off and **bootstraps the realised returns 1000× for confidence
intervals on Sharpe / max-drawdown**, written into the HTML report.

---

## All scripts explained

### Entry points / interfaces

| Script | Purpose |
|--------|---------|
| `app.py` | FastAPI dashboard — EMA backtest/optimize, live forward tester, TSMOM Signal tab. See [API.md](API.md). |
| `run_live.py` | Start the live Bybit trading loop (EMA strategy). |
| `run_tsmom_daemon.py` | Run the unattended TSMOM daily-rebalance daemon (`live/tsmom_daemon.py`) — breakers, kill-switch, startup reconciliation, persisted book. |
| `run_forward_test.py` | Time-boxed forward test on Bybit testnet. |
| `run_backtest.py` | EMA backtest via the live-fetcher path (synthetic or fetched). |
| `run_backtest_csv.py` | EMA backtest on real CSV/Parquet; `--mc N` Monte Carlo, multi-symbol portfolio summary. |
| `run_dryrun.py` / `run_dryrun_multi.py` | Regime-switching GBM synthetic dry run with a MockBroker (no API key). |

### TSMOM (the survivor) — validation suite

| Script | Purpose |
|--------|---------|
| `run_tsmom_compare.py` | Sweep lookbacks; per-asset and pooled net performance. |
| `run_tsmom_validate.py` | Multi-fold walk-forward fold-stability t-test (`--folds`, `--rebalance`, `--funding_bps`). |
| `run_tsmom_significance.py` | Newey-West HAC + stationary-bootstrap Sharpe CI on the book. |
| `run_tsmom_portfolio.py` | Pooled equal-capital 3-major book equity + diversification read. |
| `run_tsmom_universe.py` | Universe-widening study (11 coins) — *refutes* "just add more assets." |
| `run_tsmom_signal.py` | Print today's per-leg target positions for a given equity. |
| `run_tsmom_holdout.py` | Most-conservative test: locked config over the recent N months vs buy & hold. |
| `run_monthly_reopt.py` | **Continuous walk-forward re-optimisation** — download 2y, tune on 18mo IS, validate on 6mo OOS, gate, and (if it clears) rewrite `config/settings.py` + commit. `--dry-run` previews; `--force` overrides the drift alert. |

#### Continuous re-optimisation (`run_monthly_reopt.py`)

The deployable TSMOM params live in **one place** — `TSMOM_DEPLOY_PARAMS` in
`config/settings.py` (every consumer builds its `TsmomParams` from it). Markets
evolve, so this script is meant to run monthly (cron / CI) and keep that config
honest without manual re-tuning:

1. Downloads the latest **2 years** of 1h data for BTC/ETH/SOL (best-effort —
   falls back to the cache if offline).
2. Holds out the most recent **6 months (OOS)**; tunes lookback + vol-target on
   the **18 months (IS)** before it (grid search, max portfolio Sharpe). IS and
   OOS never overlap, and OOS is looked at *once*, as validation.
3. Applies the new config **only if** OOS Sharpe > 0.5 **and** the existing
   deploy gate (`analysis/tsmom_gate.py`) passes on the full 2-year book.
4. **Stability alert:** if any param drifts > 20% from the live value, the run is
   *flagged for human review* and **not** auto-applied (re-run with `--force`).
5. Logs every run to `reopt_history.csv` (tracked in git) — the audit trail the
   dashboard's **Parameter Drift** chart (TSMOM tab) plots over time.

```bash
python run_monthly_reopt.py --dry-run     # preview: change nothing, make no commit
python run_monthly_reopt.py               # full monthly run (download → tune → gate → commit)
python run_monthly_reopt.py --no-download --force   # cached data; apply despite a drift flag
```

### Refuted strategies — screens (kept for the record)

| Script | Purpose |
|--------|---------|
| `run_xsmom_compare.py` | Cross-sectional momentum screen — refuted (just beta, −86% DD). |
| `run_funding_compare.py` | Funding-rate arb screen — refuted (funding ≪ cost). |
| `run_statarb_compare.py` | BTC–ETH Kalman stat-arb screen — refuted (no fast 1h reversion). |
| `run_iv_overlay_compare.py` | DVOL implied-vol overlay on TSMOM — Sharpe-neutral (validated but OFF). |

### EMA-engine analysis / robustness

| Script | Purpose |
|--------|---------|
| `run_real_compare.py` | Chronological IS/OOS across *fixed* configs (no grid search → no overfit); `--rolling N` for WFO folds. |
| `run_trail_optimize.py` | Walk-forward optimisation of trailing-stop params. |
| `run_adx_compare.py` | ADX-filter on/off comparison. |
| `run_robustness.py` | Parameter-sensitivity sweep (flags overfitting-prone params). |
| `test_engine.py` | Quick engine smoke test. |

### Data downloaders (`data/`)

| Module | Source | Notes |
|--------|--------|-------|
| `download_binance.py` | Binance Vision mirror | Keyless OHLCV, works under geo-restriction; the primary real-data path. |
| `download_dvol.py` | Deribit | DVOL implied-vol index (the "crypto VIX"), BTC + ETH only. |
| `download_funding.py` | OKX | Funding history; public window ~3 months. |
| `download_funding_history.py` | Binance Vision | Keyless monthly funding dumps back to 2020 (multi-year). |
| `download_onchain.py` | Coin Metrics community | Keyless MVRV / exchange flows / active addresses. |

### Analysis library (`analysis/`)

| Module | Purpose |
|--------|---------|
| `significance.py` | Newey-West HAC t-stats, annualised Sharpe, stationary-bootstrap Sharpe CI, HAC OLS slope test. |
| `edge_gate.py` | Programmatic go/no-go for the EMA strategy (across-fold Sharpe t-ratio). |
| `tsmom_gate.py` | Programmatic go/no-go for the TSMOM book (book HAC + SOL fold). `--iv-overlay`. |
| `benchmark.py` | Multi-seed harness on the real engine (`gbm` vs `realistic` generators). |
| `montecarlo.py` | Bootstrap the trade sequence → return / maxDD distribution, P(loss). |
| `portfolio.py` | Combine per-symbol results into a portfolio view (correlation, diversification). |
| `sensitivity.py` | Parameter-sensitivity analysis. |
| `report.py` | Plotly HTML report (equity, drawdown, PnL histogram, monthly heatmap). |
| `signal_funnel.py` | Per-filter pass/cumulative counts — *why so few trades?* |
| `regime_breakdown.py` | Per-year net PnL vs buy & hold; flags thin (<10-trade) buckets. |
| `signal_research.py` | Predictor research (next-day return HAC slope tests for alt-data). |
| `export.py` | Trades → DataFrame / CSV. |

---

## Testing

```bash
python -m pytest tests/ -q       # ~400 unit/integration tests
python -m pytest tests/e2e/ -q   # full-pipeline end-to-end suite (network-free)
```

The unit suite covers indicators, signals, risk manager, backtest engine,
optimizer, every strategy module, the significance/gate tooling, data loaders,
and live trader parity (with an injected `MockBroker`). The `tests/e2e/` suite
exercises the whole pipeline — data load → signal → backtest → gate → dashboard
API → live trader — against synthetic broker doubles, so it runs without
network access.

---

## Operations, CI/CD & data pipeline

**CI gates** (`.github/workflows/`, run on every PR) — the merge bar:
pytest + coverage → `ruff` → `black --check` → `mypy` → `pip-audit`. The Docker
workflow additionally builds and smoke-tests the image, lints the Dockerfile
with **hadolint**, scans it with **Trivy**, and runs **ShellCheck** over the
deployment scripts.

**Release & deploy** — the image carries OCI metadata labels and is published to
**GHCR** on release tags. `scripts/deploy.sh` + the operator `Makefile` drive a
one-command deploy; `scripts/smoke_test.sh` is the post-deploy health probe.
`docker-compose` ships with a `docker-compose.override.yml.example` for local
overrides, and state is snapshotted by a scheduled systemd backup timer
(`scripts/backup.sh`).

**Monitoring** — `/health` for liveness, `/metrics` for Prometheus scraping, and
`/api/metrics/live` for the equity/PnL/realised-funding time-series. An optional
Prometheus + Grafana overlay (`docker-compose.monitoring.yml`) is available for a
turnkey dashboard.

**Data pipeline** (`data/`) — beyond the keyless downloaders, the cache is
guarded end-to-end: a **quality gate** with a versioned manifest and a parquet
store, **incremental gap-aware backfill** that resumes from the last cached bar,
**atomic cache writes** (no half-written CSVs on interruption), and quality
validation for both OHLCV and auxiliary (non-OHLCV) series. A single
refresh runner chains the whole flow: backfill → manifest → quality.

---

## Live-trading parity (important)

The live trader and backtest engine share signal generation and risk logic, but
known differences remain — most importantly **no partial TP in live**
(`live/trader.py` places a single full-size TP). Either implement reduce-only
TP1 management on testnet, or backtest with `partial_tp_enable=False` to match.
See `LIVE_CHECKLIST.md §7` for the full parity list, and note that **the live
trader still runs the EMA strategy — deploying TSMOM requires a daily-rebalance
execution loop** (documented as the next step in [RUNBOOK.md](RUNBOOK.md)).

Recent live-hardening behaviour to be aware of:

- Accepted EMA limit entries remain pending until Bybit reports a filled
  position; stale unfilled orders are cancelled after five minutes.
- Exchange position-query failures preserve local state and block lifecycle
  changes until the exchange is reachable again.

---

## Risk disclosure

⚠️ Live mode trades real money. Crypto is highly volatile and past backtest
performance — even net of modeled costs — does not guarantee future results.
Start on testnet, then small sizes. Never risk more than you can afford to lose.
