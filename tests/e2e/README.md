# End-to-end integration tests

These tests exercise the **full pipeline across component boundaries** — the gaps
that unit tests miss because each unit passes in isolation while the seams
between them silently break.

```bash
pytest tests/e2e/ -v
```

## Design rules

- **No real API keys, no network, no exchange.** Brokers are in-memory doubles
  (`tests/e2e/synth.py`) and the dashboard is driven via Starlette's
  `TestClient` (in-process ASGI, no socket).
- **No dependency on the gitignored `data/cache` dump.** Every price series is
  generated deterministically by `make_ohlcv` (seeded), so the suite runs
  identically on a laptop and in CI.
- **Each test is standalone and fast** (well under the 60 s budget).
- **Failures are actionable** — assertions carry messages that name what broke.

## What each file covers

| File | Pipeline under test |
|------|---------------------|
| `test_full_backtest_pipeline.py` | data → signal → backtest → metrics → deploy-gate bar (Sharpe > 0.3 on a seeded BTC uptrend) |
| `test_live_signal_pipeline.py`   | data → live TSMOM target → `TsmomTrader` rebalance plan → fills (signs/sizes valid, scales with equity, converges) |
| `test_dashboard_api.py`          | FastAPI `/api/tsmom/signal`, `/api/tsmom/backtest`, `/api/metrics/live` → 200 + valid JSON |
| `test_paper_trading_smoke.py`    | `TsmomDaemon` over 48 simulated hours: open/close, equity+heartbeat tracking, drawdown breaker + critical alert, kill-switch |
| `test_consistency.py`            | determinism (bit-identical reruns) and no look-ahead (appending a bar can't rewrite history) |
| `test_failure_modes.py`          | broker dies mid-trade & recovers, unknown state refused, corrupted/garbage data rejected, data outage survived |

## Shared helpers

`tests/e2e/synth.py` holds the deterministic OHLCV factory, CSV writers, and the
broker doubles (`FakeBroker`, `FlakyBroker`, `UnknownStateBroker`). Fixtures in
`conftest.py` build the BTC uptrend, the three trending majors, and a seeded
temp cache for the API tests.
