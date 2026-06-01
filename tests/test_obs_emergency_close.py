"""Structured-event coverage for live/emergency_close.py (the kill switch).

Asserts the audit trail in /api/logs (component=emergency_close): a start
event every invocation, one emergency_closed per successful close, one
emergency_close_failed per failure (exception, None-return, or query error),
and a summary carrying the closed/failed counts.
"""

from __future__ import annotations

import importlib

import pytest

import live.emergency_close as ec
from live.emergency_close import emergency_close_all


class MockBroker:
    def __init__(self, positions=None, close_returns=None, close_raises=None):
        self.positions = positions or {}
        self.close_returns = close_returns or {}
        self.close_raises = close_raises or set()
        self.closed = []
        self.cancelled = []

    def get_position(self, sym):
        return self.positions.get(sym)

    def cancel_all(self, sym):
        self.cancelled.append(sym)

    def close_position(self, sym, side, size):
        if sym in self.close_raises:
            raise RuntimeError("close failed")
        self.closed.append((sym, side, size))
        return self.close_returns.get(sym, {"id": "OK"})


def _live(side="long", contracts=1.0):
    return {"side": side, "contracts": contracts, "entryPrice": 100.0, "info": {}}


@pytest.fixture(autouse=True)
def _isolate_state(monkeypatch):
    monkeypatch.setattr(ec, "load_state", lambda: {})
    monkeypatch.setattr(ec, "save_state", lambda risk: None)


@pytest.fixture
def obs(tmp_path, monkeypatch):
    monkeypatch.setenv("OBS_LOG_FILE", str(tmp_path / "events.jsonl"))
    import utils.obs_log as obs_log

    importlib.reload(obs_log)
    return obs_log


def test_successful_close_emits_start_closed_summary(obs):
    broker = MockBroker(positions={"BTC/USDT:USDT": _live("long", 0.5)})
    emergency_close_all(broker, symbols=["BTC/USDT:USDT"], notify=None)

    start = obs.read_events(component="emergency_close", event="emergency_close_start")
    assert len(start) == 1
    assert start[0]["level"] == "critical"

    closed = obs.read_events(component="emergency_close", event="emergency_closed")
    assert len(closed) == 1
    assert closed[0]["symbol"] == "BTC/USDT:USDT"
    assert closed[0]["side"] == "long"
    assert closed[0]["size"] == 0.5

    summary = obs.read_events(component="emergency_close", event="emergency_close_summary")[0]
    assert summary["n_closed"] == 1
    assert summary["n_failed"] == 0


def test_close_exception_emits_failed(obs):
    broker = MockBroker(
        positions={"ETH/USDT:USDT": _live("short", 2.0)}, close_raises={"ETH/USDT:USDT"}
    )
    emergency_close_all(broker, symbols=["ETH/USDT:USDT"], notify=None)

    failed = obs.read_events(component="emergency_close", event="emergency_close_failed")
    assert len(failed) == 1
    assert failed[0]["symbol"] == "ETH/USDT:USDT"
    assert "close failed" in failed[0]["reason"]
    assert obs.read_events(event="emergency_closed") == []

    summary = obs.read_events(event="emergency_close_summary")[0]
    assert summary["n_failed"] == 1
    assert summary["n_closed"] == 0


def test_none_return_emits_failed(obs):
    # Broker accepts the call but returns no order → position may still be open.
    broker = MockBroker(
        positions={"SOL/USDT:USDT": _live("long", 3.0)},
        close_returns={"SOL/USDT:USDT": None},
    )
    emergency_close_all(broker, symbols=["SOL/USDT:USDT"], notify=None)
    failed = obs.read_events(event="emergency_close_failed")
    assert len(failed) == 1
    assert failed[0]["reason"] == "close_position returned None"


def test_no_positions_still_emits_start_and_summary(obs):
    emergency_close_all(MockBroker(positions={}), symbols=["BTC/USDT:USDT"], notify=None)
    assert len(obs.read_events(event="emergency_close_start")) == 1
    summary = obs.read_events(event="emergency_close_summary")[0]
    assert summary["n_results"] == 0
