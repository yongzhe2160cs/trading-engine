# Deployment Guide — Zero to Live

A step-by-step path from a fresh clone to a guarded live TSMOM book, through five
escalating stages. **Do not skip stages.** Each one buys confidence the next one
depends on.

```
  Stage 0  Environment        →  clone, venv, deps, .env
  Stage 1  Data               →  download real OHLCV
  Stage 2  Validate the edge  →  run the deploy gate (must PASS)
  Stage 3  Paper / dry-run    →  live data, no real orders
  Stage 4  Testnet            →  real order plumbing, fake money
  Stage 5  Production         →  real money, small, monitored
```

Companion docs:

- [`SIGNAL_GUIDE.md`](SIGNAL_GUIDE.md) / [`RISK_GUIDE.md`](RISK_GUIDE.md) — what you're
  deploying and how it's risk-gated.
- [`LIVE_CHECKLIST.md`](../LIVE_CHECKLIST.md) — the formal pre-launch go/no-go (the
  authority; this guide is the walkthrough).
- [`TESTNET_GUIDE.md`](../TESTNET_GUIDE.md) — testnet specifics.
- [`RUNBOOK.md`](../RUNBOOK.md) — day-to-day operations and incident response.

> **The honest caveat up front.** The only configuration that clears the significance
> gate is the **TSMOM** book (SOL-led, `lookback=720`, daily rebalance). The legacy
> EMA-cross strategy is **refuted** on real data — do not deploy it with real money. This
> guide deploys TSMOM.

---

## Stage 0 — Environment

### 0.1 Clone and create a virtualenv

The project requires **Python 3.12+** (production deps are pinned from a 3.12 venv).

```bash
git clone <repo-url> trader && cd trader
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

> The repo is `trading-engine` on GitHub and `trader` locally — don't rely on the
> directory name. A separate `.venv-ml` (Python 3.11) exists only for the refuted ML
> experiments; you don't need it.

### 0.2 Configure credentials

```bash
cp .env.example .env
```

Edit `.env`:

```ini
BYBIT_API_KEY=...           # testnet key first (Stage 4)
BYBIT_API_SECRET=...
TESTNET=true                # KEEP true until Stage 5

# Optional alerting (strongly recommended before live)
ALERT_WEBHOOK_URL=          # Slack/Discord incoming webhook, or ntfy.sh
NTFY_TOPIC=                 # pick a topic, subscribe the ntfy app
TELEGRAM_BOT_TOKEN=         # alternative: Telegram bot
TELEGRAM_CHAT_ID=
```

`TESTNET=true` is the default and the safe one. Mainnet additionally requires an explicit
`--confirm-live YES` flag at run time (Stage 5), so a single env slip can't move real
money.

### 0.3 Smoke-test the install

```bash
python -m pytest -q          # full suite (or rely on CI — see CONTRIBUTING.md)
python -c "import ccxt, pandas, numpy, scipy, fastapi; print('deps ok')"
```

---

## Stage 1 — Get real data

TSMOM is validated on **real** BTC/ETH/SOL 1h candles, not synthetic. The downloader pulls
keyless OHLCV from the `data-api.binance.vision` mirror (works under geo-restriction where
`api.binance.com` is blocked):

```bash
python data/download_binance.py \
    --symbols BTCUSDT ETHUSDT SOLUSDT \
    --interval 1h \
    --start 2021-01-01 \
    --out data/cache
```

This writes `data/cache/BTC_USDT_USDT_1h.csv` (and ETH/SOL) — the perp-labelled filenames
the gate and daemon expect. The `data/cache/` directory is gitignored and fully
reproducible. ~5.4 years is ~47 k bars per symbol.

Verify:

```bash
ls -la data/cache/*_1h.csv
```

---

## Stage 2 — Validate the edge (the deploy gate)

**This is the hard gate. If it doesn't PASS, you do not deploy.** It is `LIVE_CHECKLIST`
§3b made executable.

```bash
python -m analysis.tsmom_gate --dir data/cache
echo "exit code: $?"          # 0 = PASS, 1 = FAIL
```

It judges the *deployable* config (`config.settings.TSMOM_DEPLOY_PARAMS`) net of
conservative funding, and requires **both**:

1. **Return-level bar (high power):** the equal-capital 3-major book's daily returns are
   significant — Newey-West HAC two-sided `p < 0.05` **and** the stationary-bootstrap 95 %
   Sharpe CI excludes 0.
2. **Fold bar (conservative robustness):** SOL clears `|t| ≥ 2` across 12 folds.

Sample PASS output:

```
TSMOM DEPLOY GATE — config lb=720, rebalance 24 bars, lev cap 1.0, funding 1.0 bps/8h
==============================================================================
  [1] return-level (book)  Sharpe=+1.15  HAC p=0.008  boot CI=[+0.30,+1.95]  -> PASS
  [2] fold test (SOL)      t=2.18  verdict=PASS                              -> PASS
==============================================================================
  OVERALL: PASS — TSMOM clears both bars
```

If it FAILs, **stop**. The release pipeline runs this exact gate; a failing gate means the
edge has decayed or the data is wrong. See [`RUNBOOK.md`](../RUNBOOK.md).

Inspect today's intended targets without trading:

```bash
python run_tsmom_signal.py        # prints per-leg direction/weight/position for your equity
```

---

## Stage 3 — Paper trading (live data, no orders)

Watch the strategy run against **real live market data** with a simulated broker — no API
keys, no orders, zero risk:

```bash
python run_paper.py                  # mainnet public data, $10k paper equity
python run_paper.py --equity 5000
python run_paper.py --testnet        # testnet public data
```

Every signal and would-be trade is logged to `logs/paper_trades.log` with UTC timestamps.
Run it for at least a few rebalance cycles and confirm: signals look sane, sizing matches
your expectation from [`RISK_GUIDE.md`](RISK_GUIDE.md), and nothing errors.

For a single guarded **dry-run** rebalance of the TSMOM book (the real planning path,
still no orders):

```bash
python run_tsmom_daemon.py --once          # dry run, prints the orders it *would* send
```

---

## Stage 4 — Testnet (real plumbing, fake money)

Now exercise the actual order path against Bybit testnet. Get keys at
<https://testnet.bybit.com/app/user/api-management>, put them in `.env`, keep
`TESTNET=true`.

### 4.1 Pre-flight

The daemon runs pre-flight automatically, but you can check it explicitly. Pre-flight
**fails loudly** on: missing credentials, unreachable/​unauthenticated exchange, balance
below minimum, stuck/unmanaged positions, or ERROR-level config. See `live/preflight.py`.

### 4.2 One guarded rebalance on testnet

```bash
python run_tsmom_daemon.py --once --execute      # testnet (default), real testnet orders
```

`--execute` is what turns a dry run into real (testnet) orders. Without `--mainnet` it
targets testnet. Confirm the orders appear on the testnet account and the positions match
the planned targets.

### 4.3 Run the daemon continuously on testnet

```bash
python run_tsmom_daemon.py --execute --hour 0
```

This starts the long-running loop: it rebalances once per UTC day (at `--hour`), persists
its position book and circuit-breaker state across restarts, reconciles against the
exchange on startup, beats a heartbeat, and **gates every rebalance behind the
RiskManager breakers, a re-run of the deploy gate, and a kill-switch file**. Useful flags:

| Flag | Default | Meaning |
| --- | --- | --- |
| `--hour N` | `0` | UTC hour to rebalance (0–23). |
| `--sizing-mode` | `equal` | `equal` \| `mvo` \| `risk-parity` weighting across sleeves. |
| `--dynamic-risk` | off | Apply vol-regime/drawdown/correlation gross-exposure overlays. |
| `--no-gate` | off | Skip the per-rebalance deploy-gate check (**not recommended**). |
| `--max-data-age-hours` | `2.0` | Refuse to trade on stale OHLCV. |
| `--once` | off | One rebalance then exit (cron-friendly). |

**Kill switch.** Create the file `data/tsmom.kill` (path overridable via
`TSMOM_KILL_SWITCH`) and the daemon flattens the book and stops trading at the next loop.
This is your panic button — test it on testnet before you trust it live.

Let it run for a meaningful window (days, ideally across at least one rebalance and one
restart) and verify: heartbeat updates, state persists across a deliberate restart, the
kill switch works, and the deploy gate still passes each day.

---

## Stage 5 — Production (real money)

> Only after a clean testnet forward test, a green deploy gate, and a re-read of
> [`LIVE_CHECKLIST.md`](../LIVE_CHECKLIST.md). Start **small** — the validated edge is real
> but modest (book Sharpe ~1.1, ~−19 % max drawdown), and the edge is concentrated in SOL.

### 5.1 Switch credentials and flip the env

1. Put **mainnet** API keys in `.env` (scoped to derivatives trading; **no withdrawal
   permission**).
2. Set `TESTNET=false`.
3. Fund the account with an amount you can afford to lose entirely. The −19 % historical
   drawdown is leverage-invariant; plan for worse.

### 5.2 Launch with the explicit live confirmation

Mainnet execution is **doubly guarded** — it requires both `--mainnet` and the literal
`--confirm-live YES`:

```bash
python run_tsmom_daemon.py --execute --mainnet --confirm-live YES --hour 0
```

Without `--confirm-live YES` the process refuses to start (exit code 2). This is
intentional friction.

### 5.3 Run it as a managed service

Don't run it in a terminal you'll close. The repo ships Docker/compose, systemd units, a
`deploy.sh`, and a `Makefile` (PRs #142–148). Key facts:

- Use the **`python:3.12-slim`** base image (not 3.11 — `settings.py` and pinned deps need
  3.12+).
- `settings.py` creates `data/`, `results/`, `logs/` at import; if you run as non-root,
  `chown` those to the service user.
- `GET /health` is the liveness endpoint for your orchestrator.

See the DevOps infra and [`RUNBOOK.md`](../RUNBOOK.md) for the systemd/compose specifics.

### 5.4 Monitoring (set this up *before* 5.2)

| What | Where |
| --- | --- |
| Live equity / PnL / realised funding | `GET /api/metrics/live`, `GET /metrics` (Prometheus) — `live/metrics.py` |
| Recent alerts | `GET /api/alerts` |
| Decision-path event log | `GET /api/logs` — structured JSON events (rebalance start/execute/veto/block, flatten, breaker trips, data outages) from `utils/obs_log.py`; filter with `?component=tsmom_daemon&level=warning`. Backed by `logs/events.jsonl` (override path with `OBS_LOG_FILE`). |
| Heartbeat | `data/tsmom_heartbeat.json` — `live/heartbeat.py` + `live/tsmom_monitor.py` |
| Funding break-even | Alert fires when cumulative realised funding exceeds the ~0.7 bp/8h accrual by `FUNDING_ALERT_OVERSHOOT` (20 %) |

Wire `ALERT_WEBHOOK_URL` or `NTFY_TOPIC` so circuit-breaker trips, order failures, and
funding overshoots reach your phone. Same alert is throttled to once per `ALERT_THROTTLE_SEC`
(default 1h) so a flapping condition can't spam you.

---

## Daily operations (once live)

- **Refresh data** before each rebalance (cron the `download_binance.py` pull); the daemon
  refuses OHLCV older than `--max-data-age-hours`.
- **Watch the funding alert.** If it fires, realised funding is eroding the modeled edge —
  [`RUNBOOK.md`](../RUNBOOK.md) §8.
- **Re-run the deploy gate** periodically (it runs per-rebalance, but check the trend). A
  newly-failing gate is a deploy-stop signal.
- **A tripped breaker latches.** `max_daily_loss` / `max_total_dd` halt the daemon until an
  operator calls `resume()`; investigate *why* before resuming.
- **Monthly re-optimisation.** `run_monthly_reopt.py` rewrites `TSMOM_DEPLOY_PARAMS` only
  when a new config clears OOS Sharpe > 0.5 *and* the gate. Review its PR; the releaser
  opens PRs but never merges.

---

## Rollback

To stop trading immediately:

1. **Kill switch:** `touch data/tsmom.kill` → daemon flattens and stops at next loop.
2. **Stop the service:** `systemctl stop tsmom-daemon` (or `docker compose down`).
3. **Manually flatten** on the exchange if needed (`live/emergency_close.py` /
   [`RUNBOOK.md`](../RUNBOOK.md)).

Because state is persisted and reconciled on startup, a restart resumes safely — including
staying halted if a breaker had latched.

---

## Pre-launch checklist (condensed)

- [ ] Python 3.12+ venv, `requirements.txt` installed, tests/CI green.
- [ ] Real OHLCV in `data/cache/` (BTC/ETH/SOL, 1h, ≥ several years).
- [ ] `python -m analysis.tsmom_gate` exits **0 (PASS)**.
- [ ] Paper run looks sane (`run_paper.py`); dry-run rebalance looks sane
      (`run_tsmom_daemon.py --once`).
- [ ] Testnet: real orders fill, state persists across restart, **kill switch tested**.
- [ ] Alerting wired and verified (send a test alert).
- [ ] Mainnet keys scoped to trading only (no withdrawal); account funded with
      loss-affordable capital.
- [ ] [`LIVE_CHECKLIST.md`](../LIVE_CHECKLIST.md) re-read end to end.
- [ ] Launched as a managed service with `/health` monitored.

When every box is checked, you are clear to run Stage 5.2.

---

*See also:* [`LIVE_CHECKLIST.md`](../LIVE_CHECKLIST.md), [`TESTNET_GUIDE.md`](../TESTNET_GUIDE.md),
[`RUNBOOK.md`](../RUNBOOK.md), [`SIGNAL_GUIDE.md`](SIGNAL_GUIDE.md), [`RISK_GUIDE.md`](RISK_GUIDE.md).
