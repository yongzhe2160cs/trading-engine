"""
Tests for post-only order support in the broker and the PostOnlyExecutor
state machine (passive maker entry with bounded market fallback).

These use a MockBroker — no ccxt / network — so they run anywhere.
"""

from execution.broker import PostOnlyExecutor


class MockBroker:
    """Records calls and simulates fills deterministically.

    fill_after : posted limit fills once its attempt index >= fill_after.
                 None = limit never fills (always rests).
    reject     : post-only orders are rejected by the exchange (would cross).
    """

    def __init__(self, fill_after=None, reject=False):
        self.fill_after = fill_after
        self.reject = reject
        self.calls = []  # list of (order_type, post_only)
        self.cancels = []
        self._seq = 0

    def place_order(
        self,
        symbol,
        side,
        size,
        sl_price,
        tp_price,
        order_type=None,
        limit_price=None,
        post_only=False,
    ):
        self.calls.append((order_type, post_only))
        if post_only and self.reject:
            return None
        self._seq += 1
        return {
            "id": f"o{self._seq}",
            "type": order_type,
            "post_only": post_only,
            "_attempt": self._seq,
        }

    def order_filled(self, symbol, order):
        if order is None:
            return False
        if order.get("type") == "market":
            return True
        if self.fill_after is None:
            return False
        return order.get("_attempt", 0) >= self.fill_after

    def cancel_order(self, symbol, order_id):
        self.cancels.append(order_id)
        return True


# ── Executor: happy path (maker fill) ───────────────────────────────────────────


def test_maker_fill_on_first_attempt():
    b = MockBroker(fill_after=1)
    ex = PostOnlyExecutor(b, fallback_bars=2)
    order = ex.execute("BTC", "buy", 1.0, 90, 110, limit_price=100)
    assert order is not None
    assert order["type"] == "limit" and order["post_only"] is True
    assert b.calls == [("limit", True)]
    assert ex.pending_attempts("BTC") == 0


def test_maker_fill_on_second_bar():
    b = MockBroker(fill_after=2)
    ex = PostOnlyExecutor(b, fallback_bars=3)
    o1 = ex.execute("BTC", "buy", 1.0, 90, 110, 100)
    assert o1 is None
    o2 = ex.execute("BTC", "buy", 1.0, 90, 110, 100)
    assert o2 is not None
    assert o2["type"] == "limit"


# ── Executor: market fallback ───────────────────────────────────────────────────


def test_market_fallback_after_two_unfilled_bars():
    b = MockBroker(fill_after=None)
    ex = PostOnlyExecutor(b, fallback_bars=2)
    assert ex.execute("BTC", "buy", 1.0, 90, 110, 100) is None
    assert ex.execute("BTC", "buy", 1.0, 90, 110, 100) is None
    o3 = ex.execute("BTC", "buy", 1.0, 90, 110, 100)
    assert o3 is not None
    assert o3["type"] == "market"
    assert b.calls == [("limit", True), ("limit", True), ("market", False)]


def test_unfilled_orders_are_cancelled_before_retry():
    b = MockBroker(fill_after=None)
    ex = PostOnlyExecutor(b, fallback_bars=2)
    ex.execute("BTC", "buy", 1.0, 90, 110, 100)
    ex.execute("BTC", "buy", 1.0, 90, 110, 100)
    ex.execute("BTC", "buy", 1.0, 90, 110, 100)
    assert "o1" in b.cancels and "o2" in b.cancels


def test_post_only_rejection_counts_as_miss():
    b = MockBroker(reject=True)
    ex = PostOnlyExecutor(b, fallback_bars=2)
    r1 = ex.execute("BTC", "buy", 1.0, 90, 110, 100)
    r2 = ex.execute("BTC", "buy", 1.0, 90, 110, 100)
    r3 = ex.execute("BTC", "buy", 1.0, 90, 110, 100)
    assert r1 is None and r2 is None
    assert r3 is not None and r3["type"] == "market"


def test_fallback_bars_zero_goes_straight_to_market():
    b = MockBroker(fill_after=None)
    ex = PostOnlyExecutor(b, fallback_bars=0)
    o = ex.execute("BTC", "buy", 1.0, 90, 110, 100)
    assert o is not None and o["type"] == "market"
    assert b.calls == [("market", False)]


def test_reset_clears_state():
    b = MockBroker(fill_after=None)
    ex = PostOnlyExecutor(b, fallback_bars=2)
    ex.execute("BTC", "buy", 1.0, 90, 110, 100)
    assert ex.pending_attempts("BTC") == 1
    ex.reset("BTC")
    assert ex.pending_attempts("BTC") == 0


def test_independent_state_per_symbol():
    b = MockBroker(fill_after=None)
    ex = PostOnlyExecutor(b, fallback_bars=2)
    ex.execute("BTC", "buy", 1.0, 90, 110, 100)
    ex.execute("ETH", "buy", 1.0, 90, 110, 100)
    assert ex.pending_attempts("BTC") == 1
    assert ex.pending_attempts("ETH") == 1


# ── Broker.place_order post_only validation (no network) ─────────────────────────


class _StubExchange:
    def __init__(self):
        self.created = []

    def create_order(self, symbol, type, side, amount, price, params):
        self.created.append({"type": type, "params": params, "price": price})
        return {"id": "x1"}


def _broker_with_stub():
    from execution.broker import Broker

    b = Broker.__new__(Broker)  # bypass __init__ (no ccxt / network)
    b.ex = _StubExchange()
    return b


def test_place_order_post_only_sets_postonly_tif():
    b = _broker_with_stub()
    order = b.place_order(
        "BTC/USDT:USDT", "buy", 1.0, 90, 110, order_type="limit", limit_price=100, post_only=True
    )
    assert order == {"id": "x1"}
    assert b.ex.created[0]["params"]["timeInForce"] == "PostOnly"
    assert b.ex.created[0]["price"] == 100


def test_place_order_post_only_requires_limit():
    b = _broker_with_stub()
    order = b.place_order("BTC/USDT:USDT", "buy", 1.0, 90, 110, order_type="market", post_only=True)
    assert order is None
    assert b.ex.created == []


def test_place_order_default_is_gtc():
    b = _broker_with_stub()
    b.place_order("BTC/USDT:USDT", "buy", 1.0, 90, 110, order_type="limit", limit_price=100)
    assert b.ex.created[0]["params"]["timeInForce"] == "GoodTillCancel"
