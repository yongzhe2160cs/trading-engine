"""Tests for live/emergency_close.py — the kill switch."""
import pytest

import live.emergency_close as ec
from live.emergency_close import emergency_close_all


class MockBroker:
    def __init__(self, positions=None, close_returns=None, close_raises=None):
        self.positions = positions or {}
        self.close_returns = close_returns or {}   # sym -> return value of close_position
        self.close_raises = close_raises or set()  # syms that raise on close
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
    """No real state-file IO during these tests."""
    monkeypatch.setattr(ec, "load_state", lambda: {})
    monkeypatch.setattr(ec, "save_state", lambda risk: None)


def test_closes_all_open_positions():
    broker = MockBroker(positions={
        "BTC/USDT:USDT": _live("long", 0.5),
        "ETH/USDT:USDT": _live("short", 2.0),
    })
    results = emergency_close_all(broker, symbols=["BTC/USDT:USDT", "ETH/USDT:USDT"],
                                  notify=None)
    assert len(results) == 2
    assert all(r.closed for r in results)
    assert ("BTC/USDT:USDT", "long", 0.5) in broker.closed
    assert ("ETH/USDT:USDT", "short", 2.0) in broker.closed
    assert set(broker.cancelled) == {"BTC/USDT:USDT", "ETH/USDT:USDT"}


def test_no_positions_returns_empty():
    broker = MockBroker(positions={})
    results = emergency_close_all(broker, symbols=["BTC/USDT:USDT"], notify=None)
    assert results == []
    assert broker.closed == []


def test_close_returning_none_marks_failed():
    broker = MockBroker(positions={"BTC/USDT:USDT": _live()},
                        close_returns={"BTC/USDT:USDT": None})
    results = emergency_close_all(broker, symbols=["BTC/USDT:USDT"], notify=None)
    assert len(results) == 1 and not results[0].closed


def test_one_failure_does_not_block_others():
    broker = MockBroker(
        positions={"BTC/USDT:USDT": _live("long", 1.0),
                   "ETH/USDT:USDT": _live("long", 1.0)},
        close_raises={"BTC/USDT:USDT"},
    )
    results = emergency_close_all(broker, symbols=["BTC/USDT:USDT", "ETH/USDT:USDT"],
                                  notify=None)
    by_sym = {r.symbol: r for r in results}
    assert not by_sym["BTC/USDT:USDT"].closed
    assert by_sym["ETH/USDT:USDT"].closed
    assert ("ETH/USDT:USDT", "long", 1.0) in broker.closed


def test_no_cancel_skips_cancel_all():
    broker = MockBroker(positions={"BTC/USDT:USDT": _live()})
    emergency_close_all(broker, symbols=["BTC/USDT:USDT"], cancel_orders=False, notify=None)
    assert broker.cancelled == []


def test_state_updated_after_close(monkeypatch):
    """Closed symbols are removed from the persisted state."""
    from risk.manager import Position
    local = {"BTC/USDT:USDT": Position(symbol="BTC/USDT:USDT", side="long",
                                       entry=100, sl=98, tp=106, size=1.0)}
    monkeypatch.setattr(ec, "load_state", lambda: dict(local))
    saved = {}
    monkeypatch.setattr(ec, "save_state",
                        lambda risk: saved.update(dict(risk.open_positions)))
    broker = MockBroker(positions={"BTC/USDT:USDT": _live()})
    emergency_close_all(broker, symbols=["BTC/USDT:USDT"], notify=None)
    assert "BTC/USDT:USDT" not in saved


def test_closes_symbol_only_in_local_state(monkeypatch):
    """A position on a symbol outside the configured universe is still closed."""
    from risk.manager import Position
    monkeypatch.setattr(ec, "load_state",
                        lambda: {"DOGE/USDT:USDT": Position(
                            symbol="DOGE/USDT:USDT", side="long",
                            entry=0.1, sl=0.09, tp=0.13, size=1000)})
    broker = MockBroker(positions={"DOGE/USDT:USDT": _live("long", 1000)})
    results = emergency_close_all(broker, symbols=["BTC/USDT:USDT"], notify=None)
    assert any(r.symbol == "DOGE/USDT:USDT" and r.closed for r in results)
