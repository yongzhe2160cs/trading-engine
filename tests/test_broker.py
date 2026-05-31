"""Failure-mode tests for explicit broker position states."""
import sys
from types import SimpleNamespace

import execution.broker as broker_mod
from execution.broker import Broker, PositionStatus


class FakeExchange:
    def __init__(self, positions=None, error=None, equity=10_000):
        self.positions = positions or []
        self.error = error
        self.equity = equity
        self.orders = []

    def fetch_positions(self, symbols):
        if self.error:
            raise RuntimeError(self.error)
        return self.positions

    def amount_to_precision(self, symbol, size):
        return f"{size:.3f}"

    def price_to_precision(self, symbol, price):
        return f"{price:.2f}"

    def market(self, symbol):
        return {"limits": {"amount": {"min": 0.01}}}

    def fetch_balance(self, params):
        return {"USDT": {"total": self.equity}}

    def create_order(self, **kwargs):
        self.orders.append(kwargs)
        return {"id": "ORDER"}


def _broker(ex):
    broker = Broker.__new__(Broker)
    broker.ex = ex
    return broker


def test_position_query_distinguishes_closed_from_api_error():
    assert _broker(FakeExchange()).get_position_state("BTC").status == PositionStatus.CLOSED
    assert _broker(FakeExchange(error="outage")).get_position_state("BTC").status == PositionStatus.UNKNOWN


def test_position_query_returns_open_position():
    pos = {"contracts": 1.25, "side": "long"}
    result = _broker(FakeExchange([pos])).get_position_state("BTC")
    assert result.status == PositionStatus.OPEN
    assert result.position == pos


def test_position_query_treats_malformed_payload_as_unknown():
    for pos in [
        {"contracts": float("nan"), "side": "long"},
        {"contracts": -1, "side": "long"},
        {"contracts": 1, "side": "sideways"},
        {"contracts": 1, "side": "long", "entryPrice": float("inf")},
    ]:
        assert _broker(FakeExchange([pos])).get_position_state("BTC").status == PositionStatus.UNKNOWN


def test_get_equity_rejects_non_finite_or_non_positive_values():
    for equity in [0, -1, float("inf"), float("nan")]:
        assert _broker(FakeExchange(equity=equity)).get_equity() == 0.0


def test_normalize_amount_uses_exchange_precision_and_rejects_dust():
    broker = _broker(FakeExchange())
    assert broker.normalize_amount("BTC", 1.23456) == 1.235
    assert broker.normalize_amount("BTC", 0.001) == 0.0


def test_normalize_price_uses_exchange_tick_size():
    assert _broker(FakeExchange()).normalize_price("BTC", 123.456) == "123.46"


def test_normalize_amount_rejects_non_finite_values():
    broker = _broker(FakeExchange())
    for size in [float("inf"), float("nan"), "bad", True]:
        assert broker.normalize_amount("BTC", size) == 0.0


def test_normalize_price_rejects_non_finite_values():
    broker = _broker(FakeExchange())
    for price in [0, -1, float("inf"), float("nan"), "bad", True]:
        try:
            broker.normalize_price("BTC", price)
        except ValueError:
            pass
        else:
            raise AssertionError(f"invalid price {price} must be rejected")


def test_normalize_price_rejects_invalid_exchange_output():
    class Exchange(FakeExchange):
        def price_to_precision(self, symbol, price):
            return "inf"

    try:
        _broker(Exchange()).normalize_price("BTC", 123.0)
    except ValueError:
        pass
    else:
        raise AssertionError("invalid exchange precision output must be rejected")


def test_normalize_amount_rejects_invalid_exchange_output():
    class Exchange(FakeExchange):
        def amount_to_precision(self, symbol, size):
            return "bad"

    assert _broker(Exchange()).normalize_amount("BTC", 1.0) == 0.0


def test_close_position_rejects_invalid_position_side():
    ex = FakeExchange()
    assert _broker(ex).close_position("BTC", "sideways", 1.0) is None
    assert ex.orders == []


def test_place_market_order_rejects_invalid_controls():
    ex = FakeExchange()
    broker = _broker(ex)
    assert broker.place_market_order("BTC", "sideways", 1.0) is None
    assert broker.place_market_order("BTC", "buy", 1.0, reduce_only="yes") is None
    assert ex.orders == []


def test_place_order_rejects_invalid_controls():
    ex = FakeExchange()
    broker = _broker(ex)
    assert broker.place_order("BTC", "sideways", 1.0, 90.0, 120.0,
                              order_type="market") is None
    assert broker.place_order("BTC", "buy", 1.0, 90.0, 120.0,
                              order_type="stop") is None
    assert broker.place_order("BTC", "buy", 1.0, 90.0, 120.0,
                              order_type="limit") is None
    assert ex.orders == []


def test_make_exchange_reads_current_settings(monkeypatch):
    created = []

    class Exchange:
        def __init__(self, config):
            self.config = config
            self.sandbox = False
            created.append(self)

        def set_sandbox_mode(self, enabled):
            self.sandbox = enabled

    monkeypatch.setitem(sys.modules, "ccxt", SimpleNamespace(bybit=Exchange))
    monkeypatch.setattr(broker_mod.settings, "EXCHANGE_ID", "bybit")
    monkeypatch.setattr(broker_mod.settings, "API_KEY", "reloaded-key")
    monkeypatch.setattr(broker_mod.settings, "API_SECRET", "reloaded-secret")
    monkeypatch.setattr(broker_mod.settings, "TESTNET", True)

    ex = broker_mod.make_exchange()

    assert ex is created[0]
    assert ex.config["apiKey"] == "reloaded-key"
    assert ex.config["secret"] == "reloaded-secret"
    assert ex.sandbox is True
