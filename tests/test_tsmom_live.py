import numpy as np
import pandas as pd

from execution.broker import PositionQuery, PositionStatus
from live.tsmom_trader import TsmomTrader


class FakeBroker:
    def __init__(self, status=PositionStatus.CLOSED):
        self.status = status
        self.orders = []

    def get_position_state(self, symbol):
        return PositionQuery(self.status)

    def place_market_order(self, symbol, side, size):
        self.orders.append((symbol, side, size))
        return {"id": "ok"}


def _trend():
    idx = pd.date_range("2025-01-01", periods=1100, freq="1h", tz="UTC")
    close = pd.Series(np.linspace(100, 200, len(idx)), index=idx)
    return pd.DataFrame({"close": close})


def test_tsmom_plan_formats_exchange_symbol_and_does_not_execute_by_default():
    broker = FakeBroker()
    orders = TsmomTrader(broker).rebalance({"BTC_USDT_USDT": _trend()}, 10_000)
    assert orders[0].symbol == "BTC/USDT:USDT"
    assert broker.orders == []


def test_tsmom_refuses_unknown_exchange_state():
    broker = FakeBroker(PositionStatus.UNKNOWN)
    try:
        TsmomTrader(broker).plan({"BTC_USDT_USDT": _trend()}, 10_000)
    except RuntimeError as e:
        assert "unavailable" in str(e)
    else:
        raise AssertionError("unknown exchange state must stop rebalance planning")
