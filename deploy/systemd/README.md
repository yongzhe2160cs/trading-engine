# systemd deployment (non-Docker VPS)

Run the trading engine directly on a Linux VM under systemd, with auto-restart,
journald logging and clean start/stop of the whole stack.

## Units

| Unit | Role |
| --- | --- |
| `trading-trader.service` | the 24/7 TSMOM rebalance daemon (`run_tsmom_daemon.py`) |
| `trading-dashboard.service` | FastAPI dashboard / API on `:8080` |
| `trading-monitor.service` | keyless heartbeat watcher |
| `trading-engine.target` | groups the three so you can manage them together |
| `trading-backup.service` + `.timer` | scheduled state backup (every 6h) |

All three:

- Start **after** `network-online.target`.
- **Auto-restart** on failure (`Restart=always`, 10s back-off, capped at 5
  restarts / 5 min so a crash loop gives up instead of thrashing).
- Log to **journald** (`journalctl -u trading-trader -f`).
- Run as the unprivileged **`trader`** user with filesystem hardening.
- Read secrets from **`/opt/trading-engine/.env`** at runtime — nothing is baked
  into the unit files.

## One-time install

```bash
# 1. Code + venv at /opt/trading-engine
sudo mkdir -p /opt/trading-engine
sudo useradd --system --home /opt/trading-engine trader   # if missing
sudo chown -R trader:trader /opt/trading-engine
sudo -u trader git clone https://github.com/yongzhe2160cs/trading-engine.git /opt/trading-engine
cd /opt/trading-engine
sudo -u trader python3 -m venv .venv
sudo -u trader .venv/bin/pip install -r requirements.txt

# 2. Secrets (never committed, never baked into a unit)
sudo -u trader cp .env.example .env
sudo -u trader $EDITOR .env        # add BYBIT_API_KEY / SECRET, set TESTNET

# 3. Install + enable the units
sudo cp deploy/systemd/*.service deploy/systemd/*.target /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now trading-engine.target
```

Or just run `scripts/deploy.sh` (see that script), which performs steps 1–3
idempotently and is safe to re-run on every update.

## Going live

The trader defaults to **dry-run on testnet**. To execute on mainnet, add a
drop-in override (keeps the shipped unit unchanged):

```bash
sudo systemctl edit trading-trader.service
```

```ini
[Service]
ExecStart=
ExecStart=/opt/trading-engine/.venv/bin/python run_tsmom_daemon.py --execute --mainnet --confirm-live YES
```

```bash
sudo systemctl daemon-reload && sudo systemctl restart trading-trader
```

## Scheduled backups

The install step copies the backup unit + timer, but enable the timer once to
start the schedule (every 6h, ~14 days retained under `/opt/trading-engine/backups`):

```bash
sudo systemctl enable --now trading-backup.timer
systemctl list-timers trading-backup.timer        # next/last run
sudo systemctl start trading-backup.service       # run one backup now
journalctl -u trading-backup -f                    # backup logs
```

## Operating

```bash
systemctl status trading-engine.target          # whole stack
journalctl -u trading-trader -f                  # follow the daemon
journalctl -u trading-dashboard -f               # follow the dashboard
sudo systemctl restart trading-engine.target     # restart everything
curl -s localhost:8080/health                     # liveness probe
```
