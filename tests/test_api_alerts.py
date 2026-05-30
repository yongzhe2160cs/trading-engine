"""
API test for GET /api/alerts (app.py).

Points the module-level alerter singleton at a temp DB, seeds a couple of
alerts, and verifies the endpoint returns them newest-first. fastapi/httpx are
optional deps, so the module skips cleanly when they're absent.
"""
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

import app as appmod                        # noqa: E402
import live.alerter as alerter_mod          # noqa: E402
from live.alerter import Alerter            # noqa: E402

client = TestClient(appmod.app)


@pytest.fixture
def temp_alerter(tmp_path, monkeypatch):
    a = Alerter(log_file=tmp_path / "a.log", db_path=tmp_path / "a.db")
    # Override the process-wide singleton the endpoint resolves via get_alerter().
    monkeypatch.setattr(alerter_mod, "_alerter", a)
    return a


def test_alerts_endpoint_empty(temp_alerter):
    r = client.get("/api/alerts")
    assert r.status_code == 200
    body = r.json()
    assert body == {"count": 0, "alerts": []}


def test_alerts_endpoint_returns_seeded(temp_alerter):
    temp_alerter.alert_signal("BTC/USDT", "long", 0.5)
    temp_alerter.alert_position_closed("ETH/USDT", "long", -10.0, -0.01, "sl")
    r = client.get("/api/alerts")
    assert r.status_code == 200
    body = r.json()
    assert body["count"] == 2
    # newest first
    assert body["alerts"][0]["type"] == "position_close"
    assert body["alerts"][1]["type"] == "signal"


def test_alerts_endpoint_limit_clamped(temp_alerter):
    for i in range(5):
        temp_alerter.send("signal", f"a{i}", dedup_key=f"k{i}")
    r = client.get("/api/alerts?limit=2")
    assert r.status_code == 200
    assert r.json()["count"] == 2
