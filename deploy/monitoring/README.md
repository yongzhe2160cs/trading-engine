# Monitoring overlay — Prometheus + Grafana

Optional observability for the trading engine. The dashboard service already
exposes Prometheus-format gauges at `/metrics`; this overlay adds Prometheus to
scrape them and Grafana (pre-provisioned) to chart them.

Kept as a **separate compose file** so the default deployment stays lean, and
behind a **`monitoring` profile** so it's opt-in even when merged.

## Run

```bash
docker compose \
  -f docker-compose.yml \
  -f deploy/monitoring/docker-compose.monitoring.yml \
  --profile monitoring up -d
```

- **Prometheus** → http://localhost:9090 (30s scrape, 30d retention)
- **Grafana** → http://localhost:3000 — login `admin` / `$GRAFANA_ADMIN_PASSWORD`
  (default `admin`; set `GRAFANA_ADMIN_PASSWORD` in `.env` to change it).

Grafana boots with the Prometheus datasource and a **Trading Engine — Live**
dashboard already provisioned (equity, open/realized PnL, open positions, and
cumulative funding vs the break-even budget).

Stop just the monitoring services:

```bash
docker compose -f docker-compose.yml \
  -f deploy/monitoring/docker-compose.monitoring.yml --profile monitoring down
```

## Files

| File | Purpose |
| --- | --- |
| `docker-compose.monitoring.yml` | Prometheus + Grafana services (profile `monitoring`) |
| `prometheus.yml` | scrape config — targets `dashboard:8080/metrics` |
| `grafana/provisioning/datasources/prometheus.yml` | auto-wires the Prometheus datasource |
| `grafana/provisioning/dashboards/dashboards.yml` | loads dashboards from disk |
| `grafana/dashboards/trading-engine.json` | the starter dashboard |

## Scraped metrics

All gauges exported by the dashboard's `/metrics` (see `app.py`):
`trader_equity_usd`, `trader_open_pnl_usd`, `trader_realized_pnl_usd`,
`trader_open_positions`, `trader_cumulative_funding_usd`,
`trader_breakeven_funding_usd`, `trader_funding_breakeven_ratio`,
`trader_funding_over_breakeven`, `trader_funding_paid_interval_usd`,
`trader_last_snapshot_epoch`.
