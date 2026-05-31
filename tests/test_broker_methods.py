"""Behaviour + failure-mode tests for execution/broker.py's Broker methods.

Broker is a thin try/except wrapper over a ccxt exchange. We bypass __init__
(which would import ccxt and hit the network) via Broker.__new__ and inject a
fully in-memory FakeExchange, then exercise both the happy path and the
swallow-and-degrade error path of every method. make_exchange itself is covered
by stubbing the ccxt module.

Complements test_broker.py (which covers get_position_state) and
test_post_only_broker.py (the PostOnlyExecutor).
"""

from __future__ import annotations

import sys
import types

import pytest

import execution.broker as broker_mod
from execution.broker import Broker


class FakeExchange:
    def __init__(self):
        self.calls: list = []
        self.raise_on: set = set()
        self.balance = {"USDT": {"total": 1000.0}}
        self.funding_history: list = []
        self.positions: list = []
        self.order = {"id": "O1", "status": "open", "filled": 0.0, "amount": 1.0}
        self.ohlcv = [[1, 2, 3, 4, 5, 6]]
        self.sandbox = None

    def _maybe(self, name):
        if name in self.raise_on:
            raise RuntimeError(f"{name} failed")

    def fetch_balance(self, params=None):
        self._maybe("fetch_balance")
        return self.balance

    def fetch_funding_history(self, symbol, since=None):
        self._maybe("fetch_funding_history")
        return self.funding_history

    def fetch_positions(self, symbols):
        self._maybe("fetch_positions")
        return self.positions

    def fetch_order(self, order_id, symbol):
        self._maybe("fetch_order")
        return self.order

    def create_order(self, **kw):
        self._maybe("create_order")
        self.calls.append(("create_order", kw))
        return {"id": "NEW", **kw}

    def cancel_order(self, order_id, symbol):
        self._maybe("cancel_order")
        self.calls.append(("cancel_order", order_id, symbol))

    def cancel_all_orders(self, symbol):
        self._maybe("cancel_all_orders")
        self.calls.append(("cancel_all", symbol))

    def private_post_v5_position_trading_stop(self, params):
        self._maybe("trading_stop")
        self.calls.append(("trading_stop", params))

    def fetch_ohlcv(self, symbol, timeframe, limit=300):
        self._maybe("fetch_ohlcv")
        return self.ohlcv

    def load_markets(self):
        self.calls.append(("load_markets",))

    def set_sandbox_mode(self, on):
        self.sandbox = on


def _broker(ex):
    b = Broker.__new__(Broker)
    b.ex = ex
    return b


# ── make_exchange / _load_markets ────────────────────────────────────────────


def test_make_exchange_testnet_sets_sandbox(monkeypatch):
    created = {}

    class _Ex:
        def __init__(self, cfg):
            created["cfg"] = cfg

        def set_sandbox_mode(self, on):
            created["sandbox"] = on

    fake_ccxt = types.ModuleType("ccxt")
    setattr(fake_ccxt, broker_mod.EXCHANGE_ID, _Ex)
    monkeypatch.setitem(sys.modules, "ccxt", fake_ccxt)

    ex = broker_mod.make_exchange(testnet=True)
    assert isinstance(ex, _Ex)
    assert created["sandbox"] is True
    assert created["cfg"]["options"]["defaultType"] == "linear"


def test_make_exchange_mainnet_no_sandbox(monkeypatch):
    class _Ex:
        def __init__(self, cfg):
            pass

        def set_sandbox_mode(self, on):
            raise AssertionError("sandbox must not be set on mainnet")

    fake_ccxt = types.ModuleType("ccxt")
    setattr(fake_ccxt, broker_mod.EXCHANGE_ID, _Ex)
    monkeypatch.setitem(sys.modules, "ccxt", fake_ccxt)
    assert isinstance(broker_mod.make_exchange(testnet=False), _Ex)


def test_load_markets_delegates():
    ex = FakeExchange()
    _broker(ex)._load_markets()
    assert ("load_markets",) in ex.calls


# ── get_equity ───────────────────────────────────────────────────────────────


def test_get_equity_success():
    assert _broker(FakeExchange()).get_equity() == pytest.approx(1000.0)


def test_get_equity_failure_returns_zero():
    ex = FakeExchange()
    ex.raise_on.add("fetch_balance")
    assert _broker(ex).get_equity() == 0.0


# ── fetch_funding_paid (sign convention + fallbacks) ─────────────────────────


def test_funding_paid_flips_sign_of_amount():
    ex = FakeExchange()
    ex.funding_history = [{"amount": -5.0}, {"amount": -3.0}]  # account paid 8
    assert _broker(ex).fetch_funding_paid("BTC/USDT:USDT") == pytest.approx(8.0)


def test_funding_paid_uses_info_fallback_and_skips_bad_values():
    ex = FakeExchange()
    ex.funding_history = [
        {"amount": None, "info": {"funding": "-2.0"}},  # fallback → +2.0
        {"amount": "not-a-number"},  # unparseable → skipped
    ]
    assert _broker(ex).fetch_funding_paid("BTC/USDT:USDT") == pytest.approx(2.0)


def test_funding_paid_exception_returns_zero():
    ex = FakeExchange()
    ex.raise_on.add("fetch_funding_history")
    assert _broker(ex).fetch_funding_paid("BTC/USDT:USDT") == 0.0


# ── get_position compatibility helper ────────────────────────────────────────


def test_get_position_returns_dict_when_open():
    ex = FakeExchange()
    ex.positions = [{"contracts": 2.0, "side": "long"}]
    assert _broker(ex).get_position("BTC/USDT:USDT") == {"contracts": 2.0, "side": "long"}


def test_get_position_none_when_flat():
    assert _broker(FakeExchange()).get_position("BTC/USDT:USDT") is None


# ── fetch_order / get_order ──────────────────────────────────────────────────


def test_fetch_order_success_and_failure():
    ex = FakeExchange()
    assert _broker(ex).fetch_order("O1", "BTC/USDT:USDT") == ex.order
    ex.raise_on.add("fetch_order")
    assert _broker(ex).fetch_order("O1", "BTC/USDT:USDT") is None


# ── place_order ──────────────────────────────────────────────────────────────


def test_place_order_market_success():
    ex = FakeExchange()
    out = _broker(ex).place_order("BTC/USDT:USDT", "buy", 1.0, 90.0, 110.0, order_type="market")
    assert out["id"] == "NEW"
    kw = ex.calls[-1][1]
    assert kw["price"] is None  # market order carries no price
    assert kw["params"]["timeInForce"] == "GoodTillCancel"


def test_place_order_post_only_sets_timeinforce():
    ex = FakeExchange()
    _broker(ex).place_order(
        "BTC/USDT:USDT",
        "buy",
        1.0,
        90.0,
        110.0,
        order_type="limit",
        limit_price=100.0,
        post_only=True,
    )
    assert ex.calls[-1][1]["params"]["timeInForce"] == "PostOnly"


def test_place_order_post_only_without_limit_is_rejected():
    ex = FakeExchange()
    out = _broker(ex).place_order(
        "BTC/USDT:USDT", "buy", 1.0, 90.0, 110.0, order_type="market", post_only=True
    )
    assert out is None
    assert ex.calls == []  # never reached create_order


def test_place_order_exception_returns_none():
    ex = FakeExchange()
    ex.raise_on.add("create_order")
    assert _broker(ex).place_order("BTC/USDT:USDT", "buy", 1.0, 90.0, 110.0) is None


# ── order_filled ─────────────────────────────────────────────────────────────


def test_order_filled_none_or_missing_id():
    b = _broker(FakeExchange())
    assert b.order_filled("BTC/USDT:USDT", None) is False
    assert b.order_filled("BTC/USDT:USDT", {"no": "id"}) is False


def test_order_filled_true_when_status_closed():
    ex = FakeExchange()
    ex.order = {"id": "O1", "status": "closed", "filled": 0.0, "amount": 1.0}
    assert _broker(ex).order_filled("BTC/USDT:USDT", {"id": "O1"}) is True


def test_order_filled_true_when_filled_meets_amount():
    ex = FakeExchange()
    ex.order = {"id": "O1", "status": "open", "filled": 1.0, "amount": 1.0}
    assert _broker(ex).order_filled("BTC/USDT:USDT", {"id": "O1"}) is True


def test_order_filled_false_when_partial():
    ex = FakeExchange()
    ex.order = {"id": "O1", "status": "open", "filled": 0.5, "amount": 1.0}
    assert _broker(ex).order_filled("BTC/USDT:USDT", {"id": "O1"}) is False


# ── cancel_order / cancel_all ────────────────────────────────────────────────


def test_cancel_order_success_and_failure():
    ex = FakeExchange()
    assert _broker(ex).cancel_order("BTC/USDT:USDT", "O1") is True
    ex.raise_on.add("cancel_order")
    assert _broker(ex).cancel_order("BTC/USDT:USDT", "O1") is False


def test_cancel_all_swallows_errors():
    ex = FakeExchange()
    _broker(ex).cancel_all("BTC/USDT:USDT")
    assert ("cancel_all", "BTC/USDT:USDT") in ex.calls
    ex.raise_on.add("cancel_all_orders")
    _broker(ex).cancel_all("BTC/USDT:USDT")  # must not raise


# ── close_position / place_market_order ──────────────────────────────────────


def test_close_position_maps_side_to_reduce_only_order():
    ex = FakeExchange()
    _broker(ex).close_position("BTC/USDT:USDT", "long", 1.0)
    kw = ex.calls[-1][1]
    assert kw["side"] == "sell" and kw["params"]["reduceOnly"] is True
    _broker(ex).close_position("BTC/USDT:USDT", "short", 1.0)
    assert ex.calls[-1][1]["side"] == "buy"


def test_close_position_exception_returns_none():
    ex = FakeExchange()
    ex.raise_on.add("create_order")
    assert _broker(ex).close_position("BTC/USDT:USDT", "long", 1.0) is None


def test_place_market_order_passes_reduce_only():
    ex = FakeExchange()
    _broker(ex).place_market_order("BTC/USDT:USDT", "buy", 1.0, reduce_only=True)
    assert ex.calls[-1][1]["params"]["reduceOnly"] is True


def test_place_market_order_exception_returns_none():
    ex = FakeExchange()
    ex.raise_on.add("create_order")
    assert _broker(ex).place_market_order("BTC/USDT:USDT", "buy", 1.0) is None


# ── update_stop_loss / fetch_ohlcv ───────────────────────────────────────────


def test_update_stop_loss_cleans_symbol_and_succeeds():
    ex = FakeExchange()
    assert _broker(ex).update_stop_loss("BTC/USDT:USDT", 95.0) is True
    params = ex.calls[-1][1]
    assert params["symbol"] == "BTCUSDT"  # "/", ":USDT" stripped
    assert params["category"] == "linear"


def test_update_stop_loss_exception_returns_false():
    ex = FakeExchange()
    ex.raise_on.add("trading_stop")
    assert _broker(ex).update_stop_loss("BTC/USDT:USDT", 95.0) is False


def test_fetch_ohlcv_delegates():
    ex = FakeExchange()
    assert _broker(ex).fetch_ohlcv("BTC/USDT:USDT", "1h", limit=10) == ex.ohlcv


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
