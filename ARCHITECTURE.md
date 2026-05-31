# Architecture

This document describes the system design of the trading engine: the module
layers, how data flows through them, how the backtester / live loop / dashboard
relate, and the key design decisions (with the reasoning behind each).

For *what the strategy is and why it works*, see [STRATEGY.md](STRATEGY.md).
For *how to operate it*, see [RUNBOOK.md](RUNBOOK.md).

---

## 1. Design philosophy

The project is, first, a **measurement instrument** and only second a trading
bot. Three principles shape every module:

1. **Cost realism is non-negotiable.** A backtest that ignores fees, funding,
   slippage, and open-position drawdown lies. The engine models all four, and
   the default reported metric (`sharpe_daily`) is the honest one.
2. **Validation is separate from, and stricter than, optimisation.** Finding
   the best parameters in-sample is easy and meaningless. A strategy ships only
   after a programmatic gate confirms it is statistically significant *and*
   stable across folds, net of funding.
3. **Refutation is a first-class output.** Four of five strategies were killed
   on purpose. Their modules, tests, and findings docs are kept so the negative
   results are reproducible and the survivor's edge is contextualised.

---

## 2. Layered module map

```
┌─────────────────────────────────────────────────────────────────────┐
│  INTERFACES        app.py (FastAPI) · static/ · run_*.py scripts      │
├─────────────────────────────────────────────────────────────────────┤
│  LIVE + RISK       live/trader.py · live/tsmom_daemon.py · state      │
│                    risk/manager.py · execution/broker.py              │
├─────────────────────────────────────────────────────────────────────┤
│  EVALUATION        backtest/engine.py · backtest/optimizer.py         │
│                    backtest/forward_sim.py · analysis/* (gate,        │
│                    significance, montecarlo, portfolio, report, …)    │
├─────────────────────────────────────────────────────────────────────┤
│  STRATEGY          strategy/indicators.py · signals.py · tsmom.py     │
│                    xsmom.py · funding_arb.py · stat_arb.py ·          │
│                    iv_overlay.py                                       │
├─────────────────────────────────────────────────────────────────────┤
│  DATA              data/fetcher.py (CCXT) · csv_loader.py ·           │
│                    synthetic.py · download_*.py → data/cache/         │
├─────────────────────────────────────────────────────────────────────┤
│  CONFIG            config/settings.py · config/validate.py            │
│  UTILITIES         utils/logger.py · utils/notifier.py                │
└─────────────────────────────────────────────────────────────────────┘
```

A parallel **`core/`** package (`core/backtester.py`, `core/strategy.py`,
`core/data_manager.py`, `core/live_engine.py`, `core/optimizer.py`) came in with
the dashboard merge and provides a self-contained engine that `app.py` can use
directly. The canonical, fully-tested engine is the top-level
`backtest/` + `strategy/` + `risk/` stack; `core/` is the dashboard's embedded
variant. New strategy work goes in the top-level stack.

### Module responsibilities

**config/**
- `settings.py` — the single source of truth. `StrategyParams` (EMA windows,
  filters, trailing/partial-TP), `RiskParams` (sizing, circuit breakers),
  exchange config, fee/funding constants, paths. Dataclasses, so any run script
  or test can construct a variant without touching globals.
- `validate.py` — 20+ cross-parameter sanity checks. `LiveTrader` refuses to
  start if validation fails — config errors should never reach the exchange.

**data/**
- `fetcher.py` — CCXT OHLCV fetcher for live/backtest-from-exchange. CCXT is
  imported **lazily** so the rest of the stack is importable and testable without
  it (a deliberate parity fix — see §6).
- `csv_loader.py` — robust CSV/Parquet loader (timestamp-alias detection,
  epoch ms/s or ISO, OHLCV casing, sort/dedupe). The no-dependency path to real
  data.
- `synthetic.py` — `make_gbm_series` (random walk; measures pure cost drag) and
  `make_realistic_series` (GARCH vol clustering + AR(1) momentum/reversion +
  Student-t fat tails; tests strategy logic).
- `download_*.py` — keyless downloaders that populate `data/cache/` (gitignored,
  reproducible): Binance Vision OHLCV, Deribit DVOL, OKX + Binance Vision
  funding, Coin Metrics on-chain.

**strategy/**
- `indicators.py` — vectorised EMA, RSI, ATR, volume ratio, ADX, adaptive-SL
  multiplier, HTF-resampled trend EMA. Pure functions; each returns a Series
  aligned to the input index.
- `signals.py` — the EMA-crossover entry logic (crossover + HTF trend + RSI band
  + volume + ADX + vol/min-edge filters) producing `signal`, `sl_price`,
  `tp_price`.
- `tsmom.py` — **the survivor.** Sign-of-trailing-return direction + inverse-vol
  sizing + rebalance throttle + funding drag. Vectorised, leak-free, with a
  live-decision helper (`latest_target_positions`).
- `xsmom.py`, `funding_arb.py`, `stat_arb.py` — the refuted strategies.
- `iv_overlay.py` — the DVOL implied-vol overlay on TSMOM (validated, Sharpe-
  neutral, ships OFF).

**backtest/**
- `engine.py` — the event-driven bar-by-bar backtester for the EMA strategy.
  Models fees (maker/taker split), funding settlements, slippage, trailing +
  partial-TP exits, and a mark-to-market equity curve. Produces `BacktestResult`
  with a full `metrics()` dict.
- `optimizer.py` — grid search + walk-forward over `StrategyParams`. Default
  objective is `sharpe_daily` (the honest metric).
- `forward_sim.py` — in-sample / out-of-sample split validation.

**risk/**
- `manager.py` — `RiskManager` (position sizing, portfolio heat, correlation
  discount, ADX scaling, and the circuit breakers: daily loss, max drawdown,
  per-symbol daily loss, consecutive-loss pause) and the `Position` dataclass.
  Shared identically by backtest and live so sizing/risk logic can't diverge.

**execution/**
- `broker.py` — Bybit order placement via CCXT (also lazy-imported), including
  `update_stop_loss()` for trailing-stop pushes. A `MockBroker` is injected in
  tests and the dashboard's paper mode.

**live/**
- `trader.py` — the polling live loop. Restores state on startup, reconciles
  with the exchange, processes each symbol (manage open position → trailing-stop
  push → entry on signal), and drives the circuit breakers.
- `state.py` — JSON position-state persistence (save on every change, restore on
  startup, clear on clean exit). Survives restarts.
- `monitor.py` — operational health/heartbeat monitoring.
- `tsmom_trader.py` — `TsmomTrader`, the one-shot TSMOM rebalance command: diffs
  the live contracts against the vol-targeted TSMOM target and (optionally) fires
  the market orders to close the gap.
- `tsmom_daemon.py` — `TsmomDaemon`, the unattended daily-rebalance loop around
  `TsmomTrader`. Owns a `RiskManager` and the persisted `TsmomBook`, reconciles
  the book against the exchange on startup, gates every rebalance behind the
  circuit breakers and a kill-switch file, and flattens + halts when a breaker
  trips. Beats a liveness heartbeat on every poll chunk (even while sleeping
  between daily windows) so a monitor can tell a healthy idle daemon from a hung
  one. Clock, sleep, broker, data source, and notifier are all injectable.
- `tsmom_state.py` — `TsmomBook` persistence (positions + the RiskManager's
  drawdown/daily references and halt flag), so a restart can't silently re-arm a
  tripped breaker.

**analysis/** — the validation and reporting library (significance, gates,
Monte Carlo, portfolio, sensitivity, HTML report, signal funnel, regime
breakdown). See the README table.

**utils/** — `logger.py` (Rich-formatted logging) and `notifier.py`
(non-blocking Telegram alerts that fall back to log warnings).

---

## 3. Data flow

### Backtest (research) path

```
download_*.py ──▶ data/cache/*.csv ──▶ csv_loader.py ──▶ DataFrame (OHLCV)
                                                              │
   ┌──────────────────────────────────────────────────────────┤
   │ EMA path                              TSMOM path          │
   ▼                                       ▼                   │
add_indicators() ─▶ generate_signals()    tsmom_signals()      │
   │                       │                  │                │
   ▼                       ▼                  ▼                │
backtest/engine.run_backtest()         backtest_tsmom_portfolio()
   │                                          │
   ▼                                          ▼
BacktestResult.metrics()             analysis/significance + tsmom_gate
   │                                          │
   ▼                                          ▼
analysis/{report,montecarlo,portfolio}   PASS / FAIL verdict
```

Key invariant — **leak-freeness**: a signal computed at the close of bar *t* is
applied to the return realised from *t → t+1*. The TSMOM rebalance throttle
forward-fills positions from past rebalance bars only. Truncation-invariance
tests assert that closed trades on a truncated run are identical to the full run.

### Live (execution) path

```
fetcher.fetch_ohlcv() ─▶ add_indicators ─▶ generate_signals
                                                 │
                              RiskManager.can_trade() / size_position()
                                                 │
                                       execution/broker (Bybit)
                                                 │
                              live/state.save_state()  ◀── every change
                                                 │
                              utils/notifier (Telegram alerts)
```

The live loop reads the **last *closed* candle** (`df.iloc[-2]`) for signals so
it never acts on an in-progress bar.

### Dashboard path

```
browser ─▶ static/index.html ─▶ fetch() ─▶ app.py route
                                              │
        EMA: fetcher → run_backtest → JSON    │
        TSMOM: csv_loader → tsmom.py /         │
               tsmom_gate → JSON  ◀────────────┘
```

The TSMOM endpoints read only the cached real OHLCV and **place no orders** —
they are pure read models over the validated book.

---

## 4. How backtester, live, and dashboard interact

They are intentionally **decoupled at the process level** but **share the core
logic modules**:

| Concern | Backtest | Live | Dashboard |
|---------|----------|------|-----------|
| Indicators | `strategy/indicators` | same | same (EMA tab) |
| Signals | `strategy/signals` | same | same |
| Risk / sizing | `risk/manager` | **same instance type** | same |
| Fills | modeled (next-open + slippage) | real Bybit orders | modeled (paper) or testnet |
| Costs | fees + funding + MTM | real | modeled |
| TSMOM | `strategy/tsmom` vectorised | *not yet wired* | `tsmom.py` read model |

Because `RiskManager`, `indicators`, and `signals` are the *same code*, a backtest
and the live loop size positions and fire signals identically. The deliberate
gaps (partial TP in live, TSMOM execution loop) are documented, not hidden — see
§6 and the LIVE_CHECKLIST.

The dashboard never reaches into the live loop's state; the live forward tester
(`LiveWebTrader` in `app.py`) is its own engine instance. This keeps a crashed
or restarted dashboard from disturbing a running live trader.

---

## 5. The validation pipeline (the heart of the project)

```
            raw returns (net of fees + funding)
                          │
       ┌──────────────────┼───────────────────┐
       ▼                  ▼                    ▼
 edge_gate.py      significance.py        validate fold split
 (across-fold      (HAC t-stat,           (walk-forward,
  Sharpe t-ratio)   bootstrap Sharpe CI)   per-fold t)
       │                  │                    │
       └──────────────────┴────────────────────┘
                          ▼
              tsmom_gate.deploy_gate()
        PASS iff: book return-level significant
              AND SOL fold |t| ≥ 2
              (both net of funding)
                          ▼
                  exit 0 = deploy-eligible
```

Two complementary tests by design:

- **`edge_gate` / fold t-test** — *conservative*. Splits history into folds and
  asks whether the across-fold mean Sharpe is reliably positive. Low power, hard
  to fool, catches strategies that work only in one regime.
- **`significance.py` (HAC + bootstrap)** — *high power*. Newey-West corrects the
  t-stat for autocorrelation; the stationary bootstrap gives a Sharpe confidence
  interval. Detects a real edge the fold test might miss for lack of power.

A strategy must satisfy **both** to deploy. This is why TSMOM passes and the
others don't: XSMOM's long-only Sharpe (0.95) is real-ish but its bootstrap CI
includes 0 *and* it's indistinguishable from buy & hold — it fails the strict
gate even though a naive single split looked fine.

---

## 6. Key design decisions and why

**Lazy CCXT imports.** `data/fetcher.py` and `execution/broker.py` import `ccxt`
only when actually constructing an exchange client. *Why:* it lets the entire
strategy/backtest/risk stack — and `live/trader.py` itself — be imported and
unit-tested with no network and no ccxt installed. Live bugs (ADX scaling
silently off; circuit-breaker counters never updated) were found precisely
because the live trader became testable with an injected `MockBroker`.

**Dataclass config, not globals.** `StrategyParams` / `RiskParams` are
dataclasses with a module-level default instance. *Why:* every run script, test,
and the optimizer can build a variant (`replace(params, lookback=720)`) without
mutating shared state, which keeps grid search and parallel tests isolated.

**`sharpe_daily` as the default metric.** *Why:* the per-trade Sharpe annualises
by √(trades/yr), which overstates risk-adjusted return ~6× for a strategy only
~2–3% in the market. Optimising on per-trade Sharpe selects params that look
great on a handful of lucky trades. The optimizer default and all comparison
scripts use the calendar-daily Sharpe.

**Funding charged on held notional, not just turnover.** *Why:* the original
TSMOM screen charged cost only on position *changes* — correct for a ~1%-in EMA
book, badly wrong for a ~97%-in vol-targeted book that pays funding every 8h on
the notional it holds. Adding `funding_drag()` is what turned a borderline edge
into an honest one (and is modeled as a two-sided drag = upper bound, since real
funding is signed and a short can *earn* it).

**Daily rebalance throttle.** *Why:* hourly vol-retargeting churns the book on
noise (~66× turnover/yr) and no live desk re-trades every hour. The `rebalance`
param forward-fills the position between daily updates (leak-free). This is the
single change that flipped TSMOM to "significant."

**Mark-to-market equity curve.** *Why:* a close-only equity curve hides the
drawdown of an open position. Sampling equity every bar (realised + unrealised)
reveals ~0.7pp deeper, previously ~13%-understated drawdown. Trading logic still
keys on *realised* equity (a pure measurement change).

**Maker/taker fee split.** *Why:* resting take-profit limit orders fill as maker
(2 bps) on Bybit; entries and market exits are taker (5.5 bps). Charging a flat
taker fee everywhere over-penalises the TP legs.

**Long-only default (EMA).** *Why:* the 5.4-year real-data breakdown shows shorts
net-negative on BTC and catastrophic on SOL — crypto carries a structural long
drift and shorts pay funding to fight it. (Note: TSMOM shorts *do* contribute —
the 2022 bear's short leg adds edge — so TSMOM is long-short.)

**Separate `core/` engine for the dashboard.** *Why:* the dashboard merge brought
a self-contained engine so `app.py` has no hard dependency on in-flight changes
to the research stack. The trade-off is two engines; the rule is that validated
strategy logic lives in the top-level stack and the dashboard's TSMOM endpoints
call it directly.

---

## 7. Extension points

- **New strategy:** add `strategy/<name>.py` (vectorised, leak-free), a
  `tests/test_<name>.py`, a `run_<name>_compare.py`, and run it through
  `significance.py` + a gate. Document the verdict in `results/<NAME>_FINDINGS.md`
  — *including if it's refuted.*
- **New data source:** add a keyless `data/download_<x>.py` writing to
  `data/cache/`, a loader, and validate any predictive claim with
  `signal_research.py` (HAC slope test) before wiring it into a strategy.
- **New cost model:** edit the fee/funding constants in `config/settings.py`;
  the engine and TSMOM both read them.
- **Deploying TSMOM live:** build a daily-rebalance execution loop that diffs
  `latest_target_positions()` against live positions (testnet first). This is the
  documented next step — see [RUNBOOK.md](RUNBOOK.md).

---

## 8. Operational integrity (data, CI, deploy)

The research and execution stacks sit on top of three guard layers that exist to
keep "garbage in" and "broken out" from ever reaching a money path.

**Data integrity (`data/`).** The cache is not trusted blindly. Writes are
**atomic** (write-temp-then-rename, so an interrupted download never leaves a
half-written CSV), backfill is **incremental and gap-aware** (resumes from the
last cached bar, fills only internal gaps), and a **quality gate** validates each
series — monotonic, de-duplicated, NaT-free timestamps and a continuity check
against the expected frequency — for both OHLCV and auxiliary (non-OHLCV) series.
A versioned manifest + parquet store records what passed, and a single refresh
runner chains backfill → manifest → quality.

**CI gates (`.github/workflows/`).** Every PR must clear pytest + coverage,
`ruff`, `black`, `mypy`, and `pip-audit`; the container path adds a build +
smoke-test, hadolint, Trivy image scan, and ShellCheck. The same `tsmom_gate`
that gates strategy deployment is exercised through the dashboard API in the
`tests/e2e/` end-to-end suite, so the validation pipeline itself is covered.

**Deploy & observability.** The image is OCI-labelled and published to GHCR on
release tags; `deploy.sh`/`Makefile` drive a one-command rollout with a
post-deploy smoke test, scheduled state backups, and `/health` + `/metrics`
(Prometheus) + `/api/metrics/live` for monitoring — optionally wired to a
Prometheus + Grafana overlay.
