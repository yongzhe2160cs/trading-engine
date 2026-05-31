"""Tests for live/reconcile.py — trust-the-exchange position reconciliation."""

import pytest

from risk.manager import RiskManager, Position
import live.reconcile as rec
from live.reconcile import (
    _exchange_price,
    _exchange_side,
    position_from_exchange,
    reconcile,
)


class MockBroker:
    """Returns canned positions keyed by symbol."""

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


def _live(side="long", contracts=1.0, entry=100.0, sl=98.0, tp=106.0):
    return {
        "side": side,
        "contracts": contracts,
        "entryPrice": entry,
        "stopLossPrice": sl,
        "takeProfitPrice": tp,
        "info": {},
    }


@pytest.fixture(autouse=True)
def _no_persist(monkeypatch):
    """Don't touch the real state file during reconcile tests."""
    monkeypatch.setattr(rec, "save_state", lambda risk: None)


def _rm(*positions):
    rm = RiskManager(equity=10_000)
    for p in positions:
        rm.open_positions[p.symbol] = p
    return rm


class TestReconcile:
    def test_both_flat_no_change(self):
        rm = _rm()
        report = reconcile(rm, MockBroker(), ["BTC/USDT:USDT"])
        assert not report.changed
        assert rm.open_positions == {}

    def test_clears_stale_when_exchange_flat(self):
        rm = _rm(_pos("BTC/USDT:USDT"))
        report = reconcile(rm, MockBroker(positions={}), ["BTC/USDT:USDT"])
        assert report.changed
        assert "BTC/USDT:USDT" not in rm.open_positions
        assert report.actions[0].action == "clear_stale"

    def test_adopts_orphan_with_exchange_fields(self):
        rm = _rm()
        broker = MockBroker(
            positions={
                "BTC/USDT:USDT": _live(
                    side="long", contracts=0.5, entry=95_000.0, sl=93_000.0, tp=99_000.0
                )
            }
        )
        report = reconcile(rm, broker, ["BTC/USDT:USDT"], notify=None)
        assert report.adopted
        pos = rm.open_positions["BTC/USDT:USDT"]
        assert pos.side == "long"
        assert pos.size == pytest.approx(0.5)
        assert pos.entry == pytest.approx(95_000.0)
        assert pos.sl == pytest.approx(93_000.0)
        assert pos.sl_dist == pytest.approx(2_000.0)

    def test_adopts_orphan_without_stop(self):
        rm = _rm()
        live = {"side": "short", "contracts": 2.0, "entryPrice": 50.0, "info": {}}
        report = reconcile(
            rm, MockBroker(positions={"SOL/USDT:USDT": live}), ["SOL/USDT:USDT"], notify=None
        )
        pos = rm.open_positions["SOL/USDT:USDT"]
        assert pos.side == "short"
        assert pos.sl == 0.0
        assert pos.sl_dist == 0.0
        assert report.adopted

    def test_side_mismatch_replaced_from_exchange(self):
        rm = _rm(_pos("ETH/USDT:USDT", side="long", entry=3000.0, size=1.0))
        broker = MockBroker(
            positions={
                "ETH/USDT:USDT": _live(
                    side="short", contracts=1.0, entry=3010.0, sl=3050.0, tp=2900.0
                )
            }
        )
        report = reconcile(rm, broker, ["ETH/USDT:USDT"], notify=None)
        assert report.changed
        assert rm.open_positions["ETH/USDT:USDT"].side == "short"
        assert report.actions[0].action == "update_mismatch"

    def test_size_mismatch_updates_size(self):
        rm = _rm(_pos("ETH/USDT:USDT", side="long", entry=3000.0, size=1.0))
        broker = MockBroker(
            positions={"ETH/USDT:USDT": _live(side="long", contracts=2.5, entry=3000.0)}
        )
        report = reconcile(rm, broker, ["ETH/USDT:USDT"], notify=None)
        assert report.changed
        assert rm.open_positions["ETH/USDT:USDT"].size == pytest.approx(2.5)

    def test_in_sync_no_change(self):
        rm = _rm(_pos("ETH/USDT:USDT", side="long", entry=3000.0, size=1.0))
        broker = MockBroker(
            positions={"ETH/USDT:USDT": _live(side="long", contracts=1.0, entry=3000.0)}
        )
        report = reconcile(rm, broker, ["ETH/USDT:USDT"], notify=None)
        assert not report.changed
        assert report.actions[0].action == "ok"

    def test_notify_called_on_orphan(self):
        rm = _rm()
        sent = []
        broker = MockBroker(positions={"BTC/USDT:USDT": _live()})
        reconcile(
            rm,
            broker,
            ["BTC/USDT:USDT"],
            notify=lambda msg, level="info": sent.append((level, msg)),
        )
        assert sent and sent[0][0] == "warning"


class TestPositionFromExchange:
    def test_reads_info_fallback_keys(self):
        live = {
            "side": "buy",
            "contracts": "3",
            "info": {"avgPrice": "1.5", "stopLoss": "1.4", "takeProfit": "1.8"},
        }
        pos = position_from_exchange("XRP/USDT:USDT", live)
        assert pos.side == "long"
        assert pos.entry == pytest.approx(1.5)
        assert pos.sl == pytest.approx(1.4)
        assert pos.tp == pytest.approx(1.8)
        assert pos.size == pytest.approx(3.0)


class TestExchangeHelpers:
    def test_side_falls_back_to_contracts_sign(self):
        # No explicit side → infer direction from the signed contract count.
        assert _exchange_side({"contracts": 2.0}) == "long"
        assert _exchange_side({"contracts": -2.0}) == "short"

    def test_exchange_price_unparseable_returns_none(self):
        # A non-numeric price value degrades to None rather than raising.
        assert _exchange_price({"entryPrice": "not-a-number"}, "entryPrice") is None

    def test_exchange_price_reads_unified_field(self):
        assert _exchange_price({"entryPrice": "1.25"}, "entryPrice") == pytest.approx(1.25)


class TestReportSummary:
    def test_summary_when_unchanged(self):
        rm = _rm()
        report = reconcile(rm, MockBroker(), ["BTC/USDT:USDT"])
        assert "already matches" in report.summary()

    def test_summary_lists_actions_when_changed(self):
        # A stale local position the exchange doesn't have → clear_stale action.
        rm = _rm(_pos("BTC/USDT:USDT"))
        report = reconcile(rm, MockBroker(positions={}), ["BTC/USDT:USDT"], notify=None)
        s = report.summary()
        assert s.startswith("reconcile: ")
        assert "BTC/USDT:USDT:clear_stale" in s


class TestSideMismatchNotify:
    def test_notify_fires_on_side_mismatch(self):
        rm = _rm(_pos("ETH/USDT:USDT", side="long"))
        broker = MockBroker(positions={"ETH/USDT:USDT": _live(side="short", contracts=1.0)})
        sent = []
        reconcile(
            rm,
            broker,
            ["ETH/USDT:USDT"],
            notify=lambda msg, level="info": sent.append((level, msg)),
        )
        assert sent and sent[0][0] == "warning"
        assert "side mismatch" in sent[0][1]
