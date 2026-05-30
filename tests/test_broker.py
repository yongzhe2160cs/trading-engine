"""Failure-mode tests for explicit broker position states."""
from execution.broker import Broker, PositionStatus


class FakeExchange:
    def __init__(self, positions=None, error=None):
        self.positions = positions or []
        self.error = error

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


def test_normalize_amount_uses_exchange_precision_and_rejects_dust():
    broker = _broker(FakeExchange())
    assert broker.normalize_amount("BTC", 1.23456) == 1.235
    assert broker.normalize_amount("BTC", 0.001) == 0.0


def test_normalize_price_uses_exchange_tick_size():
    assert _broker(FakeExchange()).normalize_price("BTC", 123.456) == "123.46"
