"""
E2E #3 — Dashboard API integration.

Boots the dashboard application in-process and hits the three live endpoints —
``/api/tsmom/signal``, ``/api/tsmom/backtest`` and ``/api/metrics/live`` —
asserting each returns 200 with well-formed JSON.

The app is FastAPI, so we drive it with Starlette's ``TestClient`` rather than a
real socket: it runs the exact ASGI request path (routing, validation,
serialisation) without binding a port, which keeps the test hermetic, key-free
and well under the time budget. The two cached-data endpoints are pointed at a
seeded temp cache so they never depend on the gitignored real dump.
"""

from __future__ import annotations

import pytest

# TestClient import is cheap; importing `app` pulls the whole dashboard, so do it
# lazily inside the fixture to keep collection fast and isolate import errors.


@pytest.fixture
def client(seeded_cache, monkeypatch):
    import app as appmod
    from fastapi.testclient import TestClient

    # Point the dashboard's TSMOM data loader at our deterministic temp cache.
    monkeypatch.setattr(appmod, "TSMOM_CACHE", str(seeded_cache), raising=False)
    return TestClient(appmod.app)


def test_tsmom_signal_endpoint(client):
    r = client.get("/api/tsmom/signal?equity=10000")
    assert r.status_code == 200, r.text
    body = r.json()
    assert "legs" in body and len(body["legs"]) == 3
    for leg in body["legs"]:
        assert {"symbol", "asof", "direction", "side", "notional"} <= set(leg)
        assert leg["side"] in {"LONG", "SHORT", "FLAT"}
        assert -1.0 <= leg["direction"] <= 1.0


def test_tsmom_signal_notional_scales_with_equity(client):
    a = client.get("/api/tsmom/signal?equity=10000").json()["legs"]
    b = client.get("/api/tsmom/signal?equity=20000").json()["legs"]
    by_a = {leg["symbol"]: leg for leg in a}
    for leg in b:
        ref = by_a[leg["symbol"]]
        if abs(ref["notional"]) > 1e-6:
            # Notional scales linearly with equity, but the API rounds to cents —
            # so the 2x relationship only holds up to ~1 cent of rounding.
            assert leg["notional"] == pytest.approx(2 * ref["notional"], rel=1e-3, abs=0.02)


def test_tsmom_backtest_endpoint(client):
    r = client.get("/api/tsmom/backtest?lookback=720&rebalance=24")
    assert r.status_code == 200, r.text
    body = r.json()
    assert "metrics" in body and "equity" in body
    metrics = body["metrics"]
    for key in ("sharpe", "total_return", "max_drawdown"):
        assert key in metrics
        assert isinstance(metrics[key], (int, float))
    # Equity curve is a non-empty series of {t, v} points.
    assert len(body["equity"]) > 0
    assert {"t", "v"} <= set(body["equity"][0])


def test_metrics_live_endpoint_returns_cleanly(client):
    """Returns 200 with empty arrays even when the live loop has recorded
    nothing — the dashboard must not 500 on a cold metrics store."""
    r = client.get("/api/metrics/live?days=7")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["days"] == 7
    assert "count" in body and isinstance(body["equity_curve"], list)
    assert "funding" in body and "status" in body["funding"]


def test_all_three_endpoints_are_json(client):
    """Belt-and-suspenders: every targeted endpoint is 200 + application/json."""
    for url in (
        "/api/tsmom/signal?equity=10000",
        "/api/tsmom/backtest?lookback=720&rebalance=24",
        "/api/metrics/live?days=30",
    ):
        r = client.get(url)
        assert r.status_code == 200, f"{url} → {r.status_code}: {r.text}"
        assert r.headers["content-type"].startswith("application/json")
        assert isinstance(r.json(), dict)


def test_prometheus_metrics_endpoint(client):
    """The /metrics scrape view is 200 plain-text in Prometheus exposition
    format (HELP/TYPE lines + a gauge value), even with a cold metrics store."""
    r = client.get("/metrics")
    assert r.status_code == 200, r.text
    assert r.headers["content-type"].startswith("text/plain")
    body = r.text
    assert "# HELP trader_equity_usd" in body
    assert "# TYPE trader_equity_usd gauge" in body
    # Every metric line is `name value` and parses as a float.
    for line in body.splitlines():
        if line and not line.startswith("#"):
            name, value = line.rsplit(" ", 1)
            float(value)


def test_deploy_gate_endpoint_returns_verdict(client):
    """The programmatic deploy go/no-go returns 200 with a boolean verdict plus
    the book-return-level and SOL-fold sub-results (small folds/n_boot to stay
    responsive on the seeded data)."""
    r = client.get("/api/tsmom/deploy-gate?folds=3&n_boot=100")
    assert r.status_code == 200, r.text
    body = r.json()
    assert isinstance(body["passed"], bool)
    assert {"sharpe", "hac_p", "passes"} <= set(body["book_return_level"])
    assert "verdict" in body["sol_fold"]
