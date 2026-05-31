"""
API tests for GET /api/metrics/live and GET /metrics (app.py).

Points the module-level MetricsRecorder singleton at a temp DB, seeds a few
snapshots, and verifies the equity curve, funding status, and Prometheus
exposition. fastapi/httpx are optional deps, so the module skips cleanly when
they're absent.
"""

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

import app as appmod  # noqa: E402
import live.metrics as metrics_mod  # noqa: E402
from live.metrics import MetricsRecorder  # noqa: E402

client = TestClient(appmod.app)

T0 = 1_700_000_000.0
H8 = 8 * 3600.0


@pytest.fixture
def temp_recorder(tmp_path, monkeypatch):
    rec = MetricsRecorder(db_path=tmp_path / "m.db", alerter=_NullAlerter())
    monkeypatch.setattr(metrics_mod, "_recorder", rec)
    return rec


class _NullAlerter:
    def alert_funding_breakeven(self, *a, **k):
        return False


# ── /api/metrics/live ────────────────────────────────────────────────────────
def test_metrics_live_empty(temp_recorder):
    r = client.get("/api/metrics/live")
    assert r.status_code == 200
    body = r.json()
    assert body["count"] == 0
    assert body["equity_curve"] == []
    assert body["funding"]["status"] == "green"


def test_metrics_live_returns_curve_and_funding(temp_recorder):
    import time

    # Recent epochs so they fall inside the endpoint's real-clock 30d window.
    base = time.time()
    temp_recorder.record(equity=10_000.0, positions=[{"notional": 10_000.0}], now=base - H8)
    temp_recorder.record(
        equity=10_050.0,
        open_pnl=5.0,
        funding_paid=0.5,
        positions=[{"notional": 10_000.0}],
        now=base,
    )
    r = client.get("/api/metrics/live")
    assert r.status_code == 200
    body = r.json()
    assert body["count"] == 2
    assert body["equity_curve"][0]["equity"] == 10_000.0
    assert body["equity_curve"][-1]["equity"] == 10_050.0
    assert body["cumulative_funding"] == pytest.approx(0.5)
    assert body["breakeven_funding"] == pytest.approx(0.7)
    assert body["funding"]["status"] == "green"  # 0.5 <= 0.7


def test_metrics_live_red_when_over_breakeven(temp_recorder):
    temp_recorder.record(equity=10_000.0, positions=[{"notional": 10_000.0}], now=T0)
    temp_recorder.record(
        equity=10_000.0,
        funding_paid=1.0,
        positions=[{"notional": 10_000.0}],
        now=T0 + H8,
    )
    r = client.get("/api/metrics/live")
    assert r.json()["funding"]["status"] == "red"


def test_metrics_live_days_clamped(temp_recorder):
    r = client.get("/api/metrics/live?days=99999")
    assert r.status_code == 200
    assert r.json()["days"] == 365


# ── /metrics (Prometheus) ──────────────────────────────────────────────────────
def test_prometheus_endpoint_format(temp_recorder):
    temp_recorder.record(equity=10_000.0, positions=[{"notional": 10_000.0}], now=T0)
    temp_recorder.record(
        equity=10_050.0,
        open_pnl=5.0,
        funding_paid=0.5,
        positions=[{"notional": 10_000.0}],
        now=T0 + H8,
    )
    r = client.get("/metrics")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/plain")
    text = r.text
    assert "# HELP trader_equity_usd" in text
    assert "# TYPE trader_equity_usd gauge" in text
    assert "trader_equity_usd 10050.0" in text
    assert "trader_cumulative_funding_usd 0.5" in text
    assert "trader_open_positions 1" in text
    # Every metric line is `name value` (Prometheus exposition).
    for line in text.splitlines():
        if line and not line.startswith("#"):
            parts = line.split()
            assert len(parts) == 2
            float(parts[1])  # value parses as a number


def test_prometheus_endpoint_empty(temp_recorder):
    r = client.get("/metrics")
    assert r.status_code == 200
    assert "trader_equity_usd 0.0" in r.text
    assert "trader_funding_over_breakeven 0.0" in r.text
