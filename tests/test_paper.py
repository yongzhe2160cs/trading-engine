"""Tests for live/paper.py — simulated fills against an injected price source."""
import pytest

from live.paper import PaperBroker


def _broker(tmp_path, price=100.0, prices=None):
    """PaperBroker with an injectable price. `prices` is a mutable dict {sym: px}."""
    prices = prices if prices is not None else {}
    def price_fn(sym):
        return prices.get(sym, price)
    b = PaperBroker(initial_equity=10_000.0, price_fn=price_fn,
                    log_file=tmp_path / "paper.log")
    return b, prices


def test_place_order_records_position_and_logs(tmp_path):
    b, _ = _broker(tmp_path)
    order = b.place_order("BTC/USDT:USDT", "buy", 1.0, sl_price=98.0, tp_price=106.0,
                          limit_price=100.0)
    assert order is not None
    pos = b.get_position("BTC/USDT:USDT")
    assert pos["side"] == "long" and pos["contracts"] == 1.0
    assert (tmp_path / "paper.log").read_text().count("WOULD ENTER") == 1


def test_get_position_none_when_flat(tmp_path):
    b, _ = _broker(tmp_path)
    assert b.get_position("BTC/USDT:USDT") is None


def test_stop_loss_fill_realises_loss(tmp_path):
    b, prices = _broker(tmp_path)
    b.place_order("BTC/USDT:USDT", "buy", 1.0, sl_price=98.0, tp_price=106.0,
                  limit_price=100.0)
    prices["BTC/USDT:USDT"] = 97.0          # drops through the stop
    assert b.get_position("BTC/USDT:USDT") is None   # filled + closed
    assert b.equity == pytest.approx(10_000.0 + (98.0 - 100.0) * 1.0)   # -2
    assert b.fills[-1]["reason"] == "stop-loss"


def test_take_profit_fill_realises_gain(tmp_path):
    b, prices = _broker(tmp_path)
    b.place_order("ETH/USDT:USDT", "buy", 2.0, sl_price=90.0, tp_price=110.0,
                  limit_price=100.0)
    prices["ETH/USDT:USDT"] = 111.0
    assert b.get_position("ETH/USDT:USDT") is None
    assert b.equity == pytest.approx(10_000.0 + (110.0 - 100.0) * 2.0)   # +20
    assert b.fills[-1]["reason"] == "take-profit"


def test_short_stop_loss(tmp_path):
    b, prices = _broker(tmp_path)
    b.place_order("SOL/USDT:USDT", "sell", 1.0, sl_price=105.0, tp_price=90.0,
                  limit_price=100.0)
    prices["SOL/USDT:USDT"] = 106.0          # rises through short stop
    assert b.get_position("SOL/USDT:USDT") is None
    assert b.equity == pytest.approx(10_000.0 + (-1) * (105.0 - 100.0))   # -5


def test_close_position_realises_at_current_price(tmp_path):
    b, prices = _broker(tmp_path)
    b.place_order("BTC/USDT:USDT", "buy", 1.0, sl_price=90.0, tp_price=120.0,
                  limit_price=100.0)
    prices["BTC/USDT:USDT"] = 105.0
    b.close_position("BTC/USDT:USDT", "long", 1.0)
    assert b.get_position("BTC/USDT:USDT") is None
    assert b.equity == pytest.approx(10_005.0)
    assert b.fills[-1]["reason"] == "signal/manual"


def test_update_stop_loss(tmp_path):
    b, _ = _broker(tmp_path)
    b.place_order("BTC/USDT:USDT", "buy", 1.0, sl_price=98.0, tp_price=106.0,
                  limit_price=100.0)
    assert b.update_stop_loss("BTC/USDT:USDT", 99.5) is True
    assert b.get_position("BTC/USDT:USDT")["stopLossPrice"] == pytest.approx(99.5)
    assert b.update_stop_loss("NONE/USDT:USDT", 1.0) is False


def test_no_real_orders_ever_placed(tmp_path):
    """The paper broker must never touch a real exchange — no ccxt is created
    when a price_fn is injected."""
    b, _ = _broker(tmp_path)
    b.place_order("BTC/USDT:USDT", "buy", 1.0, 98.0, 106.0, limit_price=100.0)
    b.get_position("BTC/USDT:USDT")
    assert b._exchange is None   # never lazily built a live exchange


def test_get_equity(tmp_path):
    b, _ = _broker(tmp_path)
    assert b.get_equity() == 10_000.0
