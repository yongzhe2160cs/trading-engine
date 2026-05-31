import numpy as np
import pandas as pd
import pytest

from execution.broker import PositionQuery, PositionStatus
from live.tsmom_trader import TsmomTrader


class FakeBroker:
    def __init__(self, status=PositionStatus.CLOSED):
        self.status = status
        self.orders = []

    def get_position_state(self, symbol):
        return PositionQuery(self.status)

    def place_market_order(self, symbol, side, size, reduce_only=False):
        self.orders.append((symbol, side, size, reduce_only))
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


def test_tsmom_flip_closes_reduce_only_before_opening_new_side():
    orders = TsmomTrader(FakeBroker())._orders_for_target("BTC/USDT:USDT", 2.0, -1.0)
    assert [(o.side, o.size, o.reduce_only) for o in orders] == [
        ("sell", 2.0, True),
        ("sell", 1.0, False),
    ]


def test_tsmom_trim_is_reduce_only():
    orders = TsmomTrader(FakeBroker())._orders_for_target("BTC/USDT:USDT", -2.0, -0.5)
    assert [(o.side, o.size, o.reduce_only) for o in orders] == [
        ("buy", 1.5, True),
    ]


def test_tsmom_execution_passes_reduce_only_flag():
    broker = FakeBroker()
    trader = TsmomTrader(broker, execute=True)
    trader.plan = lambda data, equity: trader._orders_for_target("BTC/USDT:USDT", 2.0, -1.0)
    submitted = trader.rebalance({}, 10_000)
    assert broker.orders == [
        ("BTC/USDT:USDT", "sell", 2.0, True),
    ]
    assert len(submitted) == 1


@pytest.mark.parametrize("equity", [0, -1, np.inf, np.nan])
def test_tsmom_plan_rejects_invalid_equity(equity):
    with pytest.raises(ValueError, match="equity"):
        TsmomTrader(FakeBroker()).plan({"BTC_USDT_USDT": _trend()}, equity)


def test_tsmom_plan_rejects_invalid_latest_price():
    data = _trend()
    data.loc[data.index[-1], "close"] = 0
    with pytest.raises(ValueError, match="latest close"):
        TsmomTrader(FakeBroker()).plan({"BTC_USDT_USDT": data}, 10_000)


def test_tsmom_plan_rejects_empty_data():
    with pytest.raises(ValueError, match="must not be empty"):
        TsmomTrader(FakeBroker()).plan({}, 10_000)


def test_tsmom_plan_rejects_invalid_normalized_amount():
    broker = FakeBroker()
    broker.normalize_amount = lambda symbol, amount: float("nan")
    with pytest.raises(ValueError, match="normalized order size"):
        TsmomTrader(broker).plan({"BTC_USDT_USDT": _trend()}, 10_000)
