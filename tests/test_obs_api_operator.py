"""Structured-event coverage for the operator control-plane endpoints in app.py.

Verifies the audit trail at /api/logs?component=api for:
  * POST /api/forward/start  -> forward_start (with a fake trader, no CCXT)
  * POST /api/forward/stop   -> forward_stop
  * POST /api/settings/save  -> settings_saved, and CRUCIALLY that the api_key /
    api_secret never reach the event store (it is exposed via /api/logs).
"""

from __future__ import annotations

import importlib

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402


@pytest.fixture
def client_obs(tmp_path, monkeypatch):
    """App TestClient with the event log + .env writes redirected to tmp."""
    log_file = tmp_path / "events.jsonl"
    monkeypatch.setenv("OBS_LOG_FILE", str(log_file))
    import utils.obs_log as obs_log

    importlib.reload(obs_log)

    import app as appmod

    # Redirect the .env write in /api/settings/save away from the real repo file
    # and make the settings hot-reload a no-op so the test is hermetic.
    monkeypatch.setattr(appmod, "PROJECT_ROOT", str(tmp_path))
    monkeypatch.setattr(appmod.importlib, "reload", lambda m: m)
    return TestClient(appmod.app), obs_log, appmod


class _FakeTrader:
    """Stand-in for SharedLiveWebTrader: no threads, no network."""

    def __init__(self, symbol="BTC/USDT", timeframe="1m", initial_capital=10000.0):
        self.symbol = symbol
        self.timeframe = timeframe
        self.status = "IDLE"

    def start(self):
        self.status = "RUNNING"

    async def stop(self):
        self.status = "STOPPED"


def test_forward_start_and_stop_emit_events(client_obs, monkeypatch):
    client, obs, appmod = client_obs
    monkeypatch.setattr(appmod, "SharedLiveWebTrader", _FakeTrader)
    monkeypatch.setattr(appmod, "live_engine", None)

    r = client.post("/api/forward/start", json={"symbol": "ETH/USDT", "timeframe": "5m"})
    assert r.status_code == 200
    started = obs.read_events(component="api", event="forward_start")
    assert len(started) == 1
    assert started[0]["symbol"] == "ETH/USDT"
    assert started[0]["timeframe"] == "5m"

    r2 = client.post("/api/forward/stop")
    assert r2.status_code == 200
    assert len(obs.read_events(component="api", event="forward_stop")) == 1


def test_settings_saved_event_never_leaks_secrets(client_obs):
    client, obs, _ = client_obs
    r = client.post(
        "/api/settings/save",
        json={
            "exchange": "bybit",
            "api_key": "SUPERSECRETKEY123",
            "api_secret": "SUPERSECRETSECRET456",
        },
    )
    assert r.status_code == 200

    events = obs.read_events(component="api", event="settings_saved")
    assert len(events) == 1
    assert events[0]["exchange"] == "bybit"
    assert events[0]["testnet"] is True
    # The secrets must NOT appear anywhere in the recorded event.
    blob = str(events[0])
    assert "SUPERSECRETKEY123" not in blob
    assert "SUPERSECRETSECRET456" not in blob
    assert "api_key" not in events[0]
    assert "api_secret" not in events[0]
