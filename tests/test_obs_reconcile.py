"""Structured-event coverage for live/reconcile.py startup reconciliation.

Asserts the audit trail in /api/logs (component=reconcile): one
``reconcile_action`` per resolved divergence (adopt/clear/mismatch) at the
right level, a ``reconcile_summary`` every run, and silence of per-symbol
action events when local state already matches the exchange.
"""

from __future__ import annotations

import importlib

import pytest

import live.reconcile as rec
from live.reconcile import reconcile
from risk.manager import Position, RiskManager


class MockBroker:
    def __init__(self, positions=None):
        self.positions = positions or {}

    def get_position(self, sym):
        return self.positions.get(sym)


def _pos(symbol, side="long", entry=100.0, size=1.0, sl=98.0, tp=106.0):
    return Position(
        symbol=symbol,
        side=side,
        entry=entry,
        sl=sl,
        tp=tp,
        size=size,
        sl_dist=abs(entry - sl),
        best_price=entry,
    )


def _live(side="long", contracts=1.0, entry=100.0):
    return {"side": side, "contracts": contracts, "entryPrice": entry, "info": {}}


def _rm(*positions):
    rm = RiskManager(equity=10_000)
    for p in positions:
        rm.open_positions[p.symbol] = p
    return rm


@pytest.fixture(autouse=True)
def _no_persist(monkeypatch):
    monkeypatch.setattr(rec, "save_state", lambda risk: None)


@pytest.fixture
def obs(tmp_path, monkeypatch):
    monkeypatch.setenv("OBS_LOG_FILE", str(tmp_path / "events.jsonl"))
    import utils.obs_log as obs_log

    importlib.reload(obs_log)
    return obs_log


def test_in_sync_emits_only_summary(obs):
    # Both flat → no actions recorded; summary says nothing changed.
    reconcile(_rm(), MockBroker(), ["BTC/USDT:USDT"], notify=None)
    actions = obs.read_events(component="reconcile", event="reconcile_action")
    assert actions == []
    summary = obs.read_events(component="reconcile", event="reconcile_summary")
    assert len(summary) == 1
    assert summary[0]["changed"] is False
    assert summary[0]["n_diverged"] == 0
    assert summary[0]["level"] == "info"


def test_clear_stale_emits_action(obs):
    reconcile(_rm(_pos("BTC/USDT:USDT")), MockBroker(positions={}), ["BTC/USDT:USDT"], notify=None)
    actions = obs.read_events(component="reconcile", event="reconcile_action")
    assert len(actions) == 1
    assert actions[0]["action"] == "clear_stale"
    assert actions[0]["level"] == "warning"
    assert actions[0]["symbol"] == "BTC/USDT:USDT"


def test_adopt_orphan_emits_error_level(obs):
    broker = MockBroker(positions={"SOL/USDT:USDT": _live(side="short", contracts=2.0, entry=50.0)})
    reconcile(_rm(), broker, ["SOL/USDT:USDT"], notify=None)
    actions = obs.read_events(component="reconcile", event="reconcile_action")
    assert len(actions) == 1
    assert actions[0]["action"] == "adopt_orphan"
    assert actions[0]["level"] == "error"  # adoptions are high-signal

    summary = obs.read_events(component="reconcile", event="reconcile_summary")[0]
    assert summary["changed"] is True
    assert summary["n_adopted"] == 1
    assert summary["n_diverged"] == 1
