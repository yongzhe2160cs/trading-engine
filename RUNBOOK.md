# Operational Runbook

How to deploy, monitor, and operate the live trading system — and what to do when
things go wrong. This is the on-call reference. Read [LIVE_CHECKLIST.md](LIVE_CHECKLIST.md)
before a first deploy; this runbook assumes that gate is passed.

> **Two important facts before you start:**
> 1. The live trader (`live/trader.py`) runs the **EMA strategy**, which the
>    project's own validation shows has ~zero edge. The validated survivor
>    (**TSMOM**) is **not yet wired to live execution** — see
>    [§8 Deploying TSMOM](#8-deploying-tsmom-the-next-step).
> 2. Position size is 1% risk per trade with hard circuit breakers at −3% daily
>    and −10% drawdown. The system is built to halt itself; your job is mostly to
>    watch and, when needed, kill.

---

## 1. Pre-flight (every deploy)

```bash
source .venv/bin/activate
python -m pytest tests/ -q                      # all green
python -m config.validate 2>/dev/null || true   # config sanity (also runs at startup)
python -m analysis.tsmom_gate                    # research gate still PASSes (exit 0)
```

Confirm `.env`:

```
BYBIT_API_KEY=...          # Trade permission only, IP-whitelisted, NO withdrawal
BYBIT_API_SECRET=...
TESTNET=false              # true for testnet/forward test
TELEGRAM_BOT_TOKEN=...     # optional but strongly recommended for alerts
TELEGRAM_CHAT_ID=...
```

Verify the keys reach the account:

```bash
python -c "from execution.broker import Broker; print(Broker(testnet=False).get_equity())"
# → should print your real Bybit USDT balance
```

---

## 2. Deploy

### Forward test first (testnet)

```bash
# TESTNET=true in .env
python run_forward_test.py --duration-hours 48
```

Let it run at least 48h. Confirm: orders place, SL/TP attach, trailing stops
push, state persists across a restart, no unhandled exceptions in `logs/`.

### Go live (mainnet)

```bash
# TESTNET=false in .env, LIVE_CHECKLIST passed
python run_live.py
# → prompts: type YES to confirm real funds
```

Run it under a process supervisor so it restarts on crash and survives logout:

```bash
# systemd (recommended)
sudo systemctl start trader && sudo systemctl enable trader
sudo journalctl -u trader -f

# or tmux/screen for a quick start
tmux new -s trader 'source .venv/bin/activate && python run_live.py'
```

A minimal systemd unit:

```ini
[Unit]
Description=Crypto trader live loop
After=network-online.target

[Service]
WorkingDirectory=/path/to/trader
ExecStart=/path/to/trader/.venv/bin/python run_live.py
Restart=on-failure
RestartSec=30
# run_live.py prompts for YES — for unattended restart, wrap it or use a
# non-interactive entrypoint that calls live.trader.run_live(testnet=False)

[Install]
WantedBy=multi-user.target
```

> The `YES` prompt in `run_live.py` blocks unattended restarts. For supervised
> deploys, create a small non-interactive entrypoint that calls
> `from live.trader import run_live; run_live(testnet=False)` directly, and gate
> it behind a deliberate env flag.

**On startup the trader automatically:** loads central config and *refuses to
start if validation fails*; restores any persisted positions from the state file;
reconciles that state against live Bybit positions (clears stale entries, alerts
on orphans).

---

## 3. Monitor

### The built-in monitor

A separate, read-only health monitor watches the live loop:

```bash
python -m live.monitor --interval 60                 # poll every 60s
python -m live.monitor --once                        # single check, exit 0/1
python -m live.monitor --interval 60 --no-broker     # heartbeat-only (no API auth)
```

Every cycle it checks three things and alerts on any failure (to
`logs/monitor_alerts.log`, stdout, and Telegram if configured):

1. Is the live loop running? (heartbeat file present)
2. Is the heartbeat fresh? (age below threshold)
3. Do local positions match the exchange?

The monitor never trades and never mutates state. Run it as its own
service/cron alongside the trader.

### What to watch

| Signal | Where | Healthy |
|--------|-------|---------|
| Heartbeat age | `live/monitor` output | < ~2× poll interval (120s) |
| Equity / drawdown | tick log line `dd=…` | drawdown < 10% |
| Circuit-breaker alerts | Telegram / `logs/` | none firing |
| Orphan position warnings | Telegram (critical) | none |
| Open positions vs state | monitor check 3 | in sync |
| Tick errors | `logs/`, `Tick error:` | none recurring |

### Live logs

```bash
sudo journalctl -u trader -f                 # if systemd
tail -f logs/*.log                           # rotating file logs
tail -f logs/monitor_alerts.log              # monitor-raised alerts
```

The trader logs a tick line each poll: timestamp, equity, drawdown, and per-symbol
decisions (entry, trailing-SL push, blocks with reason).

### Live metrics & realised funding

Every tick the loop also records a snapshot (equity, open/realised PnL, realised
funding) to `data/metrics.db` via `live/metrics.py`, so there is a queryable
time-series — not just log lines. The recorder accrues a funding break-even
budget at the validated ~0.7 bp/8h rate on the open notional and compares it to
the funding the exchange actually charged; once realised funding runs >20% past
break-even it raises a `funding_breakeven` alert through the alerter.

```bash
curl -s localhost:8080/api/metrics/live | jq '.funding'   # green/red + ratio
curl -s localhost:8080/metrics                            # Prometheus scrape
```

### The dashboard (optional, read-only views)

```bash
python -m uvicorn app:app --host 127.0.0.1 --port 8080
```

Use `/api/tsmom/signal`, `/api/tsmom/backtest`, `/api/tsmom/gate` to view the
validated book's state. `/api/metrics/live` (equity curve + funding status) and
`/metrics` (Prometheus) expose the live time-series. These are read-only and
independent of the live loop.

---

## 4. Drawdown response

The system has automatic circuit breakers — but you should know the thresholds
and the manual escalation.

### Automatic (no action needed, but verify they fired)

| Trigger | Threshold (`RiskParams`) | Effect |
|---------|--------------------------|--------|
| Daily loss | `max_daily_loss = 3%` | **Halt all new entries** until reset / `resume()` |
| Max drawdown | `max_total_dd = 10%` | **Halt all new entries** |
| Per-symbol daily loss | `max_symbol_daily_loss = 2%` | Block new entries *for that symbol* today |
| Consecutive losses | `max_consec_losses = 4` | Pause new entries for `consec_loss_cooldown = 168h` (7 days) |
| Portfolio heat | `max_portfolio_heat = 3%` | Block new entries while total open risk ≥ cap |

Breakers block **new entries only** — existing positions keep their exchange-side
SL/TP and the trailing stop keeps updating. The bot does *not* dump positions on a
breaker; it stops adding risk.

### Runbook: drawdown hits 10%

1. **Confirm the breaker fired.** Look for the `CIRCUIT BREAKER: drawdown … >
   limit 10.0%` warning and the Telegram alert. The trader sets `_halted = True`
   and stops entering.
2. **Do not impulsively re-enable.** A 10% drawdown means the strategy is in an
   unfavourable regime. Leave it halted.
3. **Assess open positions.** Check Bybit directly. Each open position still has
   its stop. Decide per-position whether to let the stop work or close manually
   on the exchange.
4. **Investigate.** Pull recent trades (`logs/`, or `analysis/export.py`) and ask:
   is this normal variance (the modeled −10% to −19% range is *expected*), a
   regime shift, or a bug (e.g. a parity divergence)? Re-run
   `python -m analysis.tsmom_gate` and a fresh `run_real_compare.py` — has the
   edge degraded out-of-sample?
5. **Decide.**
   - *Normal variance, gate still PASSes* → after the cooldown / next day, call
     `resume()` (or restart the process, which clears `_halted`) and continue at
     **reduced size**.
   - *Edge degraded / gate FAILs* → keep halted, reduce `risk_per_trade`, or stop
     entirely. Do not re-optimise reactively (see §6).
6. **Document** the episode (date, depth, cause, action) for the monthly review.

> The deployable TSMOM book's modeled max drawdown is **−19%** and is
> leverage-invariant. A 10–19% drawdown is *within expectation*, not an emergency
> by itself — the emergency is an *unexplained* drawdown or one that breaks the
> gate.

---

## 5. Kill / emergency procedures

### Graceful stop (preferred)

The trader handles `SIGINT`/`SIGTERM` and stops **after the current tick**,
clearing state only if flat:

```bash
sudo systemctl stop trader        # systemd
# or Ctrl-C in the tmux session
# or:
kill -TERM <pid>
```

Open positions are **left on the exchange with their stops intact** and their
state persisted, so a restart restores them.

### Hard kill

```bash
kill -9 <pid>          # last resort — skips the clean-exit path
```

State is still safe (it's saved on every change, not at exit), and startup
reconciliation will re-sync with the exchange. Open positions remain on Bybit.

### Full emergency: flatten everything

The bot does **not** have a "close all" button by design (it never withdraws and
avoids panic-dumping). To flatten in an emergency:

1. **Stop the bot** (`systemctl stop trader` / `kill -TERM`).
2. **Close positions on Bybit directly** — the exchange web UI or app. This is
   the authoritative action; do not rely on the bot to flatten.
3. **Optionally revoke the API key** in Bybit if you suspect compromise.
4. **Clear stale state** once flat so a restart starts clean:
   ```bash
   python -c "from live.state import clear_state; clear_state()"
   ```

### Halt without killing (stop new risk, keep managing)

If you want to stop *new* entries but keep trailing existing stops, trip the
breaker manually — set `TESTNET` aside and instead reduce risk or, in a quick
console, call `risk.resume`'s inverse by stopping. The simplest safe lever is to
stop the process gracefully (above); existing exchange stops persist.

---

## 6. Monthly re-optimisation

The cadence is **review monthly, re-fit rarely.** This project's single loudest
warning is *don't config-fish on small samples.* Re-optimising reactively is the
fastest way to overfit.

### Monthly review (do every month)

```bash
# 1. Refresh real data (idempotent; appends new bars)
python -m data.download_binance --symbols BTCUSDT ETHUSDT SOLUSDT --start 2021-01-01

# 2. Re-run the deploy gate on the now-longer history
python -m analysis.tsmom_gate                    # exit 0 = still deploy-eligible

# 3. Recent holdout vs buy & hold (no in-window fitting)
python run_tsmom_holdout.py

# 4. Significance on the full book
python run_tsmom_significance.py --funding_bps 1.0

# 5. For the live EMA book, generalisation check
python run_real_compare.py --dir data/cache --rolling 6
```

Interpret:
- **Gate PASSes, holdout edge intact** → no change. Keep the locked config.
- **Gate PASSes but recent month weak** → expected at momentum-crash turns;
  hold, do not re-fit.
- **Gate FAILs two months running** → the edge may be decaying. *Then* consider
  reducing size or pausing — not re-optimising parameters.

### Re-fitting (rarely, deliberately)

Only re-touch parameters if the **plateau itself has moved** — verify with the
robustness sweeps, not a single best-config search:

```bash
python run_tsmom_compare.py        # is the lookback plateau still ~600–840, peak ~720?
python run_robustness.py           # EMA param sensitivity (overfitting-prone flags)
```

If you change the deployable config, it must **re-pass `tsmom_gate`** and the
lookback must remain *central* (not peak-picked) in the significant plateau.
Record the change and rationale; never silently re-tune.

---

## 7. Common incidents

| Symptom | Likely cause | Action |
|---------|--------------|--------|
| Monitor: heartbeat stale | Loop crashed / hung | Check `logs/`; restart (supervisor should auto-restart); positions safe on exchange |
| Telegram: "orphan position" | Position on Bybit the bot has no record of | Review manually; the bot has no SL/trail data for it — close or accept risk |
| Telegram: "stale state cleared" | Bot was offline when a position closed | Informational; reconciliation handled it |
| Trade blocked, reason in log | A circuit breaker is active | Expected; see §4. Resolve the underlying loss before resuming |
| Live PnL diverges from backtest | **No partial TP in live** (single full-size TP) | Known parity gap; backtest with `partial_tp_enable=False` to compare apples-to-apples (LIVE_CHECKLIST §7) |
| Data fetch failed | Exchange/network blip | Transient; loop retries next tick. Persistent → check API/IP whitelist |
| Config validation error at startup | Bad param combo in `config/settings.py` | Trader refuses to start by design; fix the flagged param |

---

## 8. Deploying TSMOM (the next step)

The validated survivor is **not yet live**. To deploy it:

1. Build a **daily-rebalance execution loop** that:
   - reads cached/live OHLCV for BTC/ETH/SOL,
   - computes `latest_target_positions()` (`strategy/tsmom.py`) once per day,
   - diffs target vs current live positions and places only the delta,
   - sizes each leg at equal capital, leverage cap 1.0.
2. **Testnet first** — run it on Bybit testnet for ≥ 2 weeks; confirm it
   rebalances once per UTC day, holds between rebalances, and pays realistic
   funding.
3. **Monitor realised funding** against the ~0.7 bp/8h break-even; the modeled
   drag is a conservative upper bound, so real performance should be *better*,
   but watch it. This is now tracked automatically — `live/metrics.py` records
   realised funding vs the break-even budget each tick and the dashboard surfaces
   a green/red status at `/api/metrics/live` (it also alerts at >20% over).
4. Gate the cutover on `tsmom_gate` PASS and a clean testnet fortnight.

Until then, treat the EMA live loop as a measurement instrument, not an
alpha source, and keep size minimal.

---

## Quick reference

```bash
# Deploy
python run_forward_test.py --duration-hours 48     # testnet
python run_live.py                                  # mainnet (prompts YES)

# Monitor
python -m live.monitor --interval 60
sudo journalctl -u trader -f
tail -f logs/monitor_alerts.log

# Kill
sudo systemctl stop trader        # graceful (after current tick)
kill -TERM <pid>                  # graceful
kill -9 <pid>                     # hard (state still safe)
# then close positions on Bybit directly for a full flatten

# Monthly
python -m data.download_binance --symbols BTCUSDT ETHUSDT SOLUSDT --start 2021-01-01
python -m analysis.tsmom_gate
python run_tsmom_holdout.py

# Clear state when flat
python -c "from live.state import clear_state; clear_state()"
```
