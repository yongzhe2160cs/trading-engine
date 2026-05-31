# Deployment Guide

How to run the trading engine 24/7 on a cloud VM. Two supported paths — pick
one:

- **[Docker Compose](#path-a--docker-compose)** — simplest; everything in
  containers on a shared volume.
- **[systemd](#path-b--systemd)** — run directly on the host with native
  service management and journald logs.

For *trading* operations once it's running (forward test → go live, drawdown
response, kill procedures, monthly re-opt) see **[RUNBOOK.md](RUNBOOK.md)** and
**[LIVE_CHECKLIST.md](LIVE_CHECKLIST.md)**. This guide is purely the infra.

The stack is three cooperating processes:

| Process | What it is | Command |
| --- | --- | --- |
| **trader** | the 24/7 guarded TSMOM daily-rebalance daemon | `run_tsmom_daemon.py` |
| **dashboard** | FastAPI UI / API on `:8080` (serves `/health`) | `uvicorn app:app` |
| **monitor** | keyless heartbeat watcher; alerts on a stale loop | `python -m live.monitor` |

They share state through `data/` (heartbeat, SQLite metrics/alerts DBs,
`live_state.json`) and `logs/`.

---

## Prerequisites

- A Linux VM (2 vCPU / 2 GB RAM is plenty). Python **3.12+** if going the
  systemd route (the codebase pins `requires-python >= 3.12`).
- Bybit API credentials.
- **Secrets live only in `.env`** — never committed, never baked into an image
  or a unit file. Start from the template:

  ```bash
  cp .env.example .env
  $EDITOR .env     # BYBIT_API_KEY / BYBIT_API_SECRET, TESTNET=true to start
  ```

> **Safety default:** every entrypoint starts in **dry-run on testnet**. Going
> live is an explicit, separate step (`--execute --mainnet --confirm-live YES`).
> Forward-test on testnet and clear `LIVE_CHECKLIST.md` first.

---

## Path A — Docker Compose

One image, three services, named volumes for state.

```bash
docker compose up -d --build      # build + start trader, dashboard, monitor
docker compose ps                 # status (+ healthchecks)
docker compose logs -f trader     # follow the daemon
curl -s localhost:8080/health     # liveness probe
docker compose down               # stop (named volumes persist state)
```

- Secrets come from `.env` via the compose `env_file:` directive — never from
  the image.
- The `dashboard` healthcheck polls `/health`; the `trader` healthcheck runs the
  monitor's one-shot heartbeat check.
- State survives `down`/`up` in the `trader-data` / `trader-logs` named volumes.

**Going live:** override the trader command (e.g. in a `docker-compose.override.yml`):

```yaml
services:
  trader:
    command: ["run_tsmom_daemon.py", "--execute", "--mainnet", "--confirm-live", "YES"]
```

---

## Path B — systemd

Run on the host with `Restart=always` and journald logging. Units live in
[`deploy/systemd/`](deploy/systemd/) — full detail in its
[README](deploy/systemd/README.md).

```bash
# code + venv at /opt/trading-engine, owned by an unprivileged `trader` user
sudo mkdir -p /opt/trading-engine
sudo useradd --system --home /opt/trading-engine trader
sudo chown -R trader:trader /opt/trading-engine
sudo -u trader git clone https://github.com/yongzhe2160cs/trading-engine.git /opt/trading-engine
cd /opt/trading-engine
sudo -u trader python3 -m venv .venv
sudo -u trader .venv/bin/pip install -r requirements.txt
sudo -u trader cp .env.example .env && sudo -u trader $EDITOR .env

# install + enable the whole stack
sudo cp deploy/systemd/*.service deploy/systemd/*.target /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now trading-engine.target
```

```bash
systemctl status trading-engine.target     # whole stack
journalctl -u trading-trader -f            # follow the daemon
```

**Going live:** a drop-in keeps the shipped unit unchanged:

```bash
sudo systemctl edit trading-trader.service
# [Service]
# ExecStart=
# ExecStart=/opt/trading-engine/.venv/bin/python run_tsmom_daemon.py --execute --mainnet --confirm-live YES
sudo systemctl daemon-reload && sudo systemctl restart trading-trader
```

---

## Updating — `scripts/deploy.sh`

One idempotent command, safe to re-run on every release. It auto-detects whether
you're on Docker or systemd:

```bash
./scripts/deploy.sh                 # git pull --ff-only, install deps, restart
./scripts/deploy.sh --mode docker   # force a mode
./scripts/deploy.sh --no-pull       # redeploy the current checkout
```

It refuses to run without `.env` and never prints secrets.

---

## Backups — `scripts/backup.sh`

The durable state — `metrics.db`, `alerts.db` (equity/PnL/funding + alert
history) and the JSON state files (`live_state.json`, `tsmom_state.json`) — lives
in the `trader-data` volume / `data/` dir. Back it up so a dead VM or volume
doesn't lose your position state and history. SQLite files are snapshotted with
the consistent online-backup API (safe while the daemon is writing).

```bash
./scripts/backup.sh                       # ./data -> ./backups, keep newest 14
./scripts/backup.sh --keep 30             # longer retention
./scripts/backup.sh --restore backups/trading-state-YYYYMMDD-HHMMSS.tar.gz
make backup                               # same, via the Makefile
```

Automate it with cron (e.g. every 6h, systemd deploy):

```cron
0 */6 * * * cd /opt/trading-engine && ./scripts/backup.sh --out-dir /var/backups/trader >> logs/backup.log 2>&1
```

Docker (named volume) — snapshot into a host `./backups` dir:

```bash
docker run --rm --entrypoint bash \
  -v trading-engine_trader-data:/app/data -v "$PWD/backups:/app/backups" \
  trading-engine:latest scripts/backup.sh
```

---

## Health & monitoring

- **`GET /health`** → `{"status":"ok","uptime_s":…,"last_heartbeat":…,"heartbeat_age_s":…}`.
  Point a load balancer or uptime monitor (UptimeRobot, Better Stack, a k8s probe)
  at it. `status` is `ok` whenever the dashboard serves; threshold on
  `heartbeat_age_s` to detect a stale trading loop.
- **`monitor`** service watches the heartbeat out-of-process and alerts (log /
  Telegram / webhook — see `.env`) when the loop goes quiet.
- **Prometheus** metrics at `/metrics`; live equity/PnL/funding JSON at
  `/api/metrics/live`.
- **Grafana + Prometheus dashboards** (optional): an opt-in overlay charts the
  `/metrics` gauges out of the box — see
  [`deploy/monitoring/`](deploy/monitoring/README.md).

---

## Makefile shortcuts

```bash
make run        # daemon locally (dry-run/testnet)
make dashboard  # serve the UI on :8080
make test       # test suite
make backtest   # run a backtest
make deploy     # scripts/deploy.sh
make logs       # follow logs (docker compose or journald)
make help       # list everything
```
