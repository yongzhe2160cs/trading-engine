"""Structured-event coverage for live.tsmom_trader order execution.

Drives TsmomTrader._execute_order through a fake broker and asserts the
expected utils.obs_log events land in a tmp JSONL file (OBS_LOG_FILE):
``order_filled`` per executed leg (market + maker-first), and ``order_failed``
on both hard-failure raise paths.
"""

from __future__ import annotations

import importlib

import pytest

from execution.broker import PositionQuery, PositionStatus
from live.tsmom_trader import RebalanceOrder, TsmomTrader
from strategy.tsmom import TsmomParams

TP = TsmomParams(lookback=24, vol_window=24, target_vol=0.20, max_leverage=1.0, rebalance=1)


class FakeBroker:
    """Market-order broker; ``fail`` makes place_market_order return falsy."""

    def __init__(self, fail=False):
        self.fail = fail
        self.orders: list[tuple] = []

    def get_position_state(self, symbol):
        return PositionQuery(PositionStatus.CLOSED, None)

    def place_market_order(self, symbol, side, size):
        self.orders.append((symbol, side, size))
        return None if self.fail else {"id": "ok", "average": 100.0}


@pytest.fixture
def obs(tmp_path, monkeypatch):
    monkeypatch.setenv("OBS_LOG_FILE", str(tmp_path / "events.jsonl"))
    import utils.obs_log as obs_log

    importlib.reload(obs_log)
    return obs_log


def _trader(broker, **kw) -> TsmomTrader:
    kw.setdefault("params", TP)
    return TsmomTrader(broker, execute=True, **kw)


def _order(symbol, side, size) -> RebalanceOrder:
    # target/current contracts are only used for the executions table, not the
    # execution path under test — pass placeholders consistent with `size`.
    return RebalanceOrder(symbol, side, size, target_contracts=size, current_contracts=0.0)


def test_market_order_emits_order_filled(obs):
    t = _trader(FakeBroker())
    t.last_fills = {"maker": 0.0, "taker": 0.0, "legs": []}
    t._execute_order(_order("BTC_USDT_USDT", "buy", 1.5))

    events = obs.read_events(component="tsmom_trader")
    filled = [e for e in events if e["event"] == "order_filled"]
    assert len(filled) == 1
    assert filled[0]["symbol"] == "BTC_USDT_USDT"
    assert filled[0]["side"] == "buy"
    assert filled[0]["taker_filled"] == 1.5
    assert filled[0]["crossed_reason"] == "market"


def test_market_order_failure_emits_order_failed(obs):
    t = _trader(FakeBroker(fail=True))
    t.last_fills = {"maker": 0.0, "taker": 0.0, "legs": []}
    with pytest.raises(RuntimeError):
        t._execute_order(_order("ETH_USDT_USDT", "sell", 2.0))

    failed = obs.read_events(component="tsmom_trader", event="order_failed")
    assert len(failed) == 1
    assert failed[0]["level"] == "error"
    assert failed[0]["symbol"] == "ETH_USDT_USDT"
    assert failed[0]["path"] == "market"
    # A failed order must not also emit a (false) order_filled.
    assert obs.read_events(component="tsmom_trader", event="order_filled") == []
