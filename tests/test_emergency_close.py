"""Tests for live/emergency_close.py — the kill switch."""

import pytest

import live.emergency_close as ec
from live.emergency_close import emergency_close_all


class MockBroker:
    def __init__(self, positions=None, close_returns=None, close_raises=None):
        self.positions = positions or {}
        self.close_returns = close_returns or {}  # sym -> return value of close_position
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
    broker = MockBroker(
        positions={
            "BTC/USDT:USDT": _live("long", 0.5),
            "ETH/USDT:USDT": _live("short", 2.0),
        }
    )
    results = emergency_close_all(broker, symbols=["BTC/USDT:USDT", "ETH/USDT:USDT"], notify=None)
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
    broker = MockBroker(positions={"BTC/USDT:USDT": _live()}, close_returns={"BTC/USDT:USDT": None})
    results = emergency_close_all(broker, symbols=["BTC/USDT:USDT"], notify=None)
    assert len(results) == 1 and not results[0].closed


def test_one_failure_does_not_block_others():
    broker = MockBroker(
        positions={"BTC/USDT:USDT": _live("long", 1.0), "ETH/USDT:USDT": _live("long", 1.0)},
        close_raises={"BTC/USDT:USDT"},
    )
    results = emergency_close_all(broker, symbols=["BTC/USDT:USDT", "ETH/USDT:USDT"], notify=None)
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

    local = {
        "BTC/USDT:USDT": Position(
            symbol="BTC/USDT:USDT", side="long", entry=100, sl=98, tp=106, size=1.0
        )
    }
    monkeypatch.setattr(ec, "load_state", lambda: dict(local))
    saved = {}
    monkeypatch.setattr(ec, "save_state", lambda risk: saved.update(dict(risk.open_positions)))
    broker = MockBroker(positions={"BTC/USDT:USDT": _live()})
    emergency_close_all(broker, symbols=["BTC/USDT:USDT"], notify=None)
    assert "BTC/USDT:USDT" not in saved


def test_closes_symbol_only_in_local_state(monkeypatch):
    """A position on a symbol outside the configured universe is still closed."""
    from risk.manager import Position

    monkeypatch.setattr(
        ec,
        "load_state",
        lambda: {
            "DOGE/USDT:USDT": Position(
                symbol="DOGE/USDT:USDT", side="long", entry=0.1, sl=0.09, tp=0.13, size=1000
            )
        },
    )
    broker = MockBroker(positions={"DOGE/USDT:USDT": _live("long", 1000)})
    results = emergency_close_all(broker, symbols=["BTC/USDT:USDT"], notify=None)
    assert any(r.symbol == "DOGE/USDT:USDT" and r.closed for r in results)


# ── failure-path coverage ────────────────────────────────────────────────────


class _QueryRaisesBroker(MockBroker):
    def get_position(self, sym):
        raise RuntimeError("position api down")


class _CancelRaisesBroker(MockBroker):
    def cancel_all(self, sym):
        raise RuntimeError("cancel boom")


def test_load_state_failure_degrades_to_empty(monkeypatch):
    # A failed local-state read must not abort the kill switch — it falls back
    # to the configured universe and still closes the exchange position.
    def boom():
        raise RuntimeError("state io")

    monkeypatch.setattr(ec, "load_state", boom)
    broker = MockBroker(positions={"BTC/USDT:USDT": _live()})
    results = emergency_close_all(broker, symbols=["BTC/USDT:USDT"], notify=None)
    assert results[0].closed


def test_position_query_failure_recorded_and_continues():
    broker = _QueryRaisesBroker(positions={"ETH/USDT:USDT": _live()})
    results = emergency_close_all(broker, symbols=["BTC/USDT:USDT", "ETH/USDT:USDT"], notify=None)
    by_sym = {r.symbol: r for r in results}
    assert by_sym["BTC/USDT:USDT"].attempted is False
    assert "position query failed" in by_sym["BTC/USDT:USDT"].detail
    # The second symbol also fails the query (same broker) → both recorded, no raise.
    assert by_sym["ETH/USDT:USDT"].attempted is False


def test_zero_size_position_is_skipped():
    broker = MockBroker(positions={"BTC/USDT:USDT": _live("long", 0.0)})
    results = emergency_close_all(broker, symbols=["BTC/USDT:USDT"], notify=None)
    assert results == []
    assert broker.closed == []


def test_cancel_failure_does_not_block_close():
    broker = _CancelRaisesBroker(positions={"BTC/USDT:USDT": _live()})
    results = emergency_close_all(broker, symbols=["BTC/USDT:USDT"], notify=None)
    assert results[0].closed  # cancel_all raised but the close still happened


def test_notify_summary_when_positions_closed():
    sent: list = []
    broker = MockBroker(positions={"BTC/USDT:USDT": _live()})
    emergency_close_all(
        broker,
        symbols=["BTC/USDT:USDT"],
        notify=lambda msg, level=None: sent.append((msg, level)),
    )
    assert sent and sent[0][1] == "critical"
    assert "EMERGENCY CLOSE" in sent[0][0]


def test_notify_warning_when_no_positions():
    sent: list = []
    broker = MockBroker(positions={})
    emergency_close_all(
        broker,
        symbols=["BTC/USDT:USDT"],
        notify=lambda msg, level=None: sent.append((msg, level)),
    )
    assert sent and sent[0][1] == "warning"


# ── _build_broker / main() CLI ──────────────────────────────────────────────


def test_build_broker_constructs_broker(monkeypatch):
    import execution.broker as eb

    captured: dict = {}

    class FakeBroker:
        def __init__(self, testnet=True):
            captured["testnet"] = testnet

    monkeypatch.setattr(eb, "Broker", FakeBroker)
    b = ec._build_broker(testnet=False)
    assert isinstance(b, FakeBroker)
    assert captured["testnet"] is False


def test_main_aborts_without_confirmation(monkeypatch):
    monkeypatch.setattr("builtins.input", lambda prompt="": "nope")

    def must_not_build(testnet):
        raise AssertionError("broker must not be built when confirmation fails")

    monkeypatch.setattr(ec, "_build_broker", must_not_build)
    assert ec.main(["--mainnet"]) == 1


def test_main_yes_runs_close_returns_zero(monkeypatch):
    broker = MockBroker(positions={"BTC/USDT:USDT": _live()})
    monkeypatch.setattr(ec, "_build_broker", lambda testnet: broker)
    assert ec.main(["--yes", "--mainnet"]) == 0
    assert broker.closed


def test_main_no_positions_returns_zero(monkeypatch):
    broker = MockBroker(positions={})
    monkeypatch.setattr(ec, "_build_broker", lambda testnet: broker)
    assert ec.main(["--yes"]) == 0


def test_main_returns_one_on_failed_close(monkeypatch):
    broker = MockBroker(positions={"BTC/USDT:USDT": _live()}, close_returns={"BTC/USDT:USDT": None})
    monkeypatch.setattr(ec, "_build_broker", lambda testnet: broker)
    assert ec.main(["--yes"]) == 1


def test_main_confirmation_accepts_CLOSE(monkeypatch):
    broker = MockBroker(positions={})
    monkeypatch.setattr(ec, "_build_broker", lambda testnet: broker)
    monkeypatch.setattr("builtins.input", lambda prompt="": "CLOSE")
    assert ec.main([]) == 0  # confirmed; no positions → success


def test_main_no_cancel_flag_skips_cancel(monkeypatch):
    broker = MockBroker(positions={"BTC/USDT:USDT": _live()})
    monkeypatch.setattr(ec, "_build_broker", lambda testnet: broker)
    ec.main(["--yes", "--no-cancel"])
    assert broker.cancelled == []


# --------------------------------------------------------------------------- #
# UNKNOWN exchange state (API error) must not be read as "flat" by the kill
# switch — regression for the get_position-collapses-error hazard (cf PR #175).
# --------------------------------------------------------------------------- #
from execution.broker import PositionQuery, PositionStatus  # noqa: E402


class StateBroker:
    """Broker exposing the explicit ``get_position_state`` API.

    ``states`` maps symbol -> PositionQuery. A missing symbol is CLOSED (flat).
    """

    def __init__(self, states=None):
        self.states = states or {}
        self.closed = []
        self.cancelled = []

    def get_position_state(self, sym):
        return self.states.get(sym, PositionQuery(PositionStatus.CLOSED))

    # Present for completeness; should NOT be consulted when get_position_state exists.
    def get_position(self, sym):
        raise AssertionError("get_position must not be used when get_position_state exists")

    def cancel_all(self, sym):
        self.cancelled.append(sym)

    def close_position(self, sym, side, size):
        self.closed.append((sym, side, size))
        return {"id": "OK"}


def test_unknown_state_is_not_closed_silently():
    """An API error (UNKNOWN) must be surfaced, never treated as flat/closed."""
    broker = StateBroker(
        states={"BTC/USDT:USDT": PositionQuery(PositionStatus.UNKNOWN, error="boom")}
    )
    results = emergency_close_all(broker, symbols=["BTC/USDT:USDT"], notify=None)
    assert len(results) == 1
    r = results[0]
    assert r.unknown is True
    assert r.closed is False and r.attempted is False
    assert broker.closed == []  # never attempted a blind close


def test_unknown_state_makes_main_exit_nonzero(monkeypatch):
    broker = StateBroker(
        states={"BTC/USDT:USDT": PositionQuery(PositionStatus.UNKNOWN, error="boom")}
    )
    monkeypatch.setattr(ec, "_build_broker", lambda testnet: broker)
    # Exchange unreadable → a position may still be open → must NOT report success.
    assert ec.main(["--yes"]) == 1


def test_unknown_surfaced_in_notification():
    captured = []
    broker = StateBroker(
        states={"BTC/USDT:USDT": PositionQuery(PositionStatus.UNKNOWN, error="boom")}
    )
    emergency_close_all(
        broker,
        symbols=["BTC/USDT:USDT"],
        notify=lambda msg, level=None: captured.append((msg, level)),
    )
    assert captured and "UNKNOWN" in captured[0][0]


def test_open_state_still_closes():
    """Sanity: the explicit-API path still closes a genuinely open position."""
    broker = StateBroker(
        states={"BTC/USDT:USDT": PositionQuery(PositionStatus.OPEN, position=_live("long", 0.5))}
    )
    results = emergency_close_all(broker, symbols=["BTC/USDT:USDT"], notify=None)
    assert len(results) == 1 and results[0].closed
    assert ("BTC/USDT:USDT", "long", 0.5) in broker.closed


def test_closed_state_is_skipped():
    broker = StateBroker(states={"BTC/USDT:USDT": PositionQuery(PositionStatus.CLOSED)})
    results = emergency_close_all(broker, symbols=["BTC/USDT:USDT"], notify=None)
    assert results == [] and broker.closed == []
