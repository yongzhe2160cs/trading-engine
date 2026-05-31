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


def _broker(ex):
    broker = Broker.__new__(Broker)
    broker.ex = ex
    return broker


def test_position_query_distinguishes_closed_from_api_error():
    assert _broker(FakeExchange()).get_position_state("BTC").status == PositionStatus.CLOSED
    assert (
        _broker(FakeExchange(error="outage")).get_position_state("BTC").status
        == PositionStatus.UNKNOWN
    )


def test_position_query_returns_open_position():
    pos = {"contracts": 1.25, "side": "long"}
    result = _broker(FakeExchange([pos])).get_position_state("BTC")
    assert result.status == PositionStatus.OPEN
    assert result.position == pos
