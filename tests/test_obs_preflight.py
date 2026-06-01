"""Structured-event coverage for live/preflight.py (the launch go/no-go gate).

Asserts the audit trail at /api/logs?component=preflight: one preflight_check
per check, a preflight_passed when all critical checks pass, and a
preflight_failed (plus the raised PreflightError) when a critical check fails.
"""

from __future__ import annotations

import importlib

import pytest

import live.preflight as pf
from live.preflight import PreflightError, assert_preflight


class MockBroker:
    def __init__(self, equity=10_000.0, positions=None, equity_raises=False):
        self._equity = equity
        self.positions = positions or {}
        self.equity_raises = equity_raises

    def get_equity(self):
        if self.equity_raises:
            raise RuntimeError("network down")
        return self._equity

    def get_position(self, sym):
        return self.positions.get(sym)


@pytest.fixture(autouse=True)
def _no_local_state(monkeypatch):
    monkeypatch.setattr(pf, "load_state", lambda: {})


@pytest.fixture
def obs(tmp_path, monkeypatch):
    monkeypatch.setenv("OBS_LOG_FILE", str(tmp_path / "events.jsonl"))
    import utils.obs_log as obs_log

    importlib.reload(obs_log)
    return obs_log


def test_pass_emits_checks_and_passed(obs, monkeypatch):
    monkeypatch.setattr(pf, "API_KEY", "k")
    monkeypatch.setattr(pf, "API_SECRET", "s")
    assert_preflight(MockBroker(equity=5_000.0), symbols=["BTC/USDT:USDT"])

    checks = obs.read_events(component="preflight", event="preflight_check")
    assert len(checks) >= 5
    assert all(c["passed"] for c in checks)

    passed = obs.read_events(component="preflight", event="preflight_passed")
    assert len(passed) == 1
    assert passed[0]["n_checks"] == len(checks)
    assert obs.read_events(event="preflight_failed") == []


def test_failure_emits_preflight_failed_and_raises(obs, monkeypatch):
    monkeypatch.setattr(pf, "API_KEY", "")  # missing creds → critical fail
    monkeypatch.setattr(pf, "API_SECRET", "")
    with pytest.raises(PreflightError):
        assert_preflight(MockBroker(equity=5_000.0), symbols=["BTC/USDT:USDT"])

    failed = obs.read_events(component="preflight", event="preflight_failed")
    assert len(failed) == 1
    assert failed[0]["level"] == "critical"
    assert "api_credentials" in failed[0]["failed"]
    # The failing check itself is recorded at error level.
    cred = [
        c
        for c in obs.read_events(component="preflight", event="preflight_check")
        if c["name"] == "api_credentials"
    ]
    assert cred and cred[0]["passed"] is False and cred[0]["level"] == "error"
    assert obs.read_events(event="preflight_passed") == []
