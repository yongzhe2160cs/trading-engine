"""Structured-event coverage for live/tsmom_monitor.py health transitions.

The monitor polls every 60s, so run_once emits a structured event only when the
health *verdict changes* — never one-per-failing-check-per-cycle. These tests
assert: degraded fires once on the first unhealthy poll (with the failed
checks), stays silent while still unhealthy, fires health_recovered on the
healthy transition, and emits nothing on a clean first poll.
"""

from __future__ import annotations

import importlib
from datetime import datetime, timezone

import pytest

from live.heartbeat import write_heartbeat
from live.tsmom_monitor import TsmomDaemonMonitor
from live.tsmom_state import TsmomBook, save_book

EX_SYMBOL = "BTC/USDT:USDT"


class FakeBroker:
    def __init__(self, positions=None):
        from execution.broker import PositionQuery, PositionStatus

        self._PQ, self._PS = PositionQuery, PositionStatus
        self._positions = dict(positions or {})

    def get_position_state(self, symbol):
        pos = self._positions.get(symbol)
        if pos is None:
            return self._PQ(self._PS.CLOSED)
        return self._PQ(self._PS.OPEN, position=pos)


@pytest.fixture
def obs(tmp_path, monkeypatch):
    monkeypatch.setenv("OBS_LOG_FILE", str(tmp_path / "events.jsonl"))
    import utils.obs_log as obs_log

    importlib.reload(obs_log)
    return obs_log


def _monitor(tmp_path, broker=None, **kw):
    kw.setdefault("heartbeat_path", tmp_path / "hb.json")
    kw.setdefault("state_path", tmp_path / "state.json")
    kw.setdefault("alert_log", tmp_path / "alerts.log")
    kw.setdefault("notify", lambda *a, **k: None)
    return TsmomDaemonMonitor(broker=broker, **kw)


def _write_healthy(tmp_path):
    write_heartbeat(
        {"strategy": "tsmom", "halted": False, "last_rebalance": "2026-05-30"},
        tmp_path / "hb.json",
    )
    save_book(TsmomBook(positions={}), tmp_path / "state.json")


def test_healthy_first_poll_emits_nothing(obs, tmp_path):
    _write_healthy(tmp_path)
    m = _monitor(tmp_path, now_fn=lambda: datetime.now(timezone.utc))
    assert m.run_once() is True
    assert obs.read_events(component="tsmom_monitor") == []


def test_degraded_fires_once_then_silent(obs, tmp_path):
    # No heartbeat file → daemon_alive fails → unhealthy.
    save_book(TsmomBook(positions={}), tmp_path / "state.json")
    m = _monitor(tmp_path, broker=FakeBroker())

    assert m.run_once() is False
    degraded = obs.read_events(component="tsmom_monitor", event="health_degraded")
    assert len(degraded) == 1
    assert degraded[0]["level"] == "critical"
    names = {f["name"] for f in degraded[0]["failed"]}
    assert "daemon_alive" in names

    # Still unhealthy on the next poll → no duplicate event.
    assert m.run_once() is False
    assert len(obs.read_events(component="tsmom_monitor", event="health_degraded")) == 1


def test_recovery_transition_emits(obs, tmp_path):
    save_book(TsmomBook(positions={}), tmp_path / "state.json")
    m = _monitor(tmp_path, broker=FakeBroker(), now_fn=lambda: datetime.now(timezone.utc))

    assert m.run_once() is False  # unhealthy (no heartbeat)
    _write_healthy(tmp_path)  # daemon comes back
    assert m.run_once() is True  # healthy transition

    recovered = obs.read_events(component="tsmom_monitor", event="health_recovered")
    assert len(recovered) == 1
