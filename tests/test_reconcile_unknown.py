"""Reconcile must never treat an unreadable exchange (API error) as 'flat'.

`broker.get_position()` returns None both when the book is genuinely flat AND
when the position query errored (PositionStatus.UNKNOWN). If reconcile trusted
that None on an API error it would clear a real open position from local state,
and the bot would stop managing (SL/TP/trailing) a position that is still open
on the exchange — a live-money hazard. These tests pin that reconcile uses the
explicit get_position_state to keep local state intact on an UNKNOWN read, while
the legacy get_position-only path still works.
"""

from execution.broker import PositionQuery, PositionStatus
from live.reconcile import reconcile
from risk.manager import Position, RiskManager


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


class StateBroker:
    """Broker exposing the explicit get_position_state API (like live Broker)."""

    def __init__(self, states):
        self.states = states  # symbol -> PositionQuery

    def get_position_state(self, sym):
        return self.states.get(sym, PositionQuery(PositionStatus.CLOSED))

    def get_position(self, sym):  # should NOT be used when state API exists
        raise AssertionError("get_position must not be called when state API is present")


class ErroringStateBroker:
    """get_position_state raises — must be handled as UNKNOWN, not flat."""

    def get_position_state(self, sym):
        raise RuntimeError("exchange 500")


class LegacyBroker:
    """Only the lossy get_position (old mocks) — legacy fallback path."""

    def __init__(self, positions):
        self.positions = positions

    def get_position(self, sym):
        return self.positions.get(sym)


def _rm_with(symbol):
    rm = RiskManager(equity=10_000)
    rm.register_position(_pos(symbol))
    return rm


def test_unknown_state_keeps_local_position():
    rm = _rm_with("BTC/USDT:USDT")
    broker = StateBroker({"BTC/USDT:USDT": PositionQuery(PositionStatus.UNKNOWN, error="timeout")})
    report = reconcile(rm, broker, ["BTC/USDT:USDT"], persist=False, notify=None)
    # Position preserved, action flagged unknown — NOT cleared.
    assert "BTC/USDT:USDT" in rm.open_positions
    assert any(a.action == "unknown" for a in report.actions)


def test_state_query_exception_keeps_local_position():
    rm = _rm_with("ETH/USDT:USDT")
    report = reconcile(rm, ErroringStateBroker(), ["ETH/USDT:USDT"], persist=False, notify=None)
    assert "ETH/USDT:USDT" in rm.open_positions
    assert any(a.action == "unknown" for a in report.actions)


def test_closed_state_still_clears_stale_local():
    # A *genuine* flat reading (CLOSED, not UNKNOWN) must still clear stale state.
    rm = _rm_with("BTC/USDT:USDT")
    broker = StateBroker({"BTC/USDT:USDT": PositionQuery(PositionStatus.CLOSED)})
    reconcile(rm, broker, ["BTC/USDT:USDT"], persist=False, notify=None)
    assert "BTC/USDT:USDT" not in rm.open_positions


def test_legacy_broker_fallback_still_clears_stale():
    # Brokers without the state API keep their old behaviour (None == flat).
    rm = _rm_with("BTC/USDT:USDT")
    reconcile(rm, LegacyBroker({}), ["BTC/USDT:USDT"], persist=False, notify=None)
    assert "BTC/USDT:USDT" not in rm.open_positions
