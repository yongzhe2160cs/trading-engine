"""
E2E #17 — Maker-first execution path & fill attribution.

By default every rebalance leg crosses the spread as a market (taker) order.
With ``maker_first=True`` the trader instead rests a passive PostOnly limit on
the near side, re-quotes the unfilled remainder up to ``maker_attempts`` times,
and only crosses as a taker for whatever is still unfilled at the end — so a leg
never silently drifts from target even if the limit never fills.

This wires the live signal → plan → execution loop against a broker double that
models a top-of-book and a configurable maker fill ratio, and checks the four
regimes the path must get right:

  * default (``maker_first=False``) → every leg is a taker;
  * limit fully fills → every leg is a maker, no market order is sent;
  * limit never fills → the whole book still reaches target via the taker
    fallback, tagged ``budget_exhausted``;
  * partial fills → maker captures what it can, taker mops up the remainder, and
    maker + taker reconcile to the planned size.

The fill attribution in ``last_fills`` (the per-leg record the executions table
persists) must always sum to the planned book. Network-free, seeded, ``_sleep``
stubbed so the re-quote loop doesn't actually wait.
"""

from __future__ import annotations

import math

import pytest

from live.tsmom_trader import TsmomTrader
from strategy.tsmom import TsmomParams
from tests.e2e.synth import FakeBroker

NO_SLEEP = lambda _s: None  # noqa: E731 — stub the re-quote wait


def _params():
    return TsmomParams(
        lookback=168, vol_window=168, target_vol=0.20, max_leverage=1.0, rebalance=24
    )


class MakerBroker(FakeBroker):
    """FakeBroker + a top-of-book and a configurable PostOnly limit fill.

    ``fill_ratio`` is the fraction of each *resting* limit that fills before it
    is cancelled (0.0 = the limit never fills → full taker fallback; 1.0 = it
    fills completely → pure maker). ``reject_limits`` makes every PostOnly order
    bounce (as Bybit does when it would cross), exercising the same no-maker
    fallback by a different route.
    """

    def __init__(self, *a, fill_ratio: float = 1.0, reject_limits: bool = False, **kw):
        super().__init__(*a, **kw)
        self.fill_ratio = float(fill_ratio)
        self.reject_limits = bool(reject_limits)
        self.limits: list = []
        self._oid = 0

    def best_quote(self, symbol: str):
        # A tight, positive book; the exact level doesn't matter for attribution.
        return (100.0, 100.1)

    def place_limit_order(self, symbol, side, size, price, post_only=False, reduce_only=False):
        if self.reject_limits:
            return None
        self._oid += 1
        # Pre-compute how much of this resting order fills before cancellation.
        filled = self.fill_ratio * float(size)
        order = {"id": f"lim{self._oid}", "filled": filled, "amount": float(size), "price": price}
        self.limits.append((symbol, side, float(size), price))
        return order

    def cancel_order(self, symbol, order_id):
        self.cancels.append((symbol, order_id))
        return True

    def filled_amount(self, symbol, order):
        try:
            return float(order.get("filled") or 0.0)
        except (TypeError, ValueError):
            return 0.0


def _ordered_size(orders) -> float:
    return sum(o.size for o in orders)


def test_default_path_is_all_taker(majors_data):
    """With maker-first off, every leg crosses as a taker and the attribution is
    pure taker — the shipped default behaviour, unchanged."""
    broker = MakerBroker(10_000.0)
    trader = TsmomTrader(broker, execute=True, params=_params(), sleep_fn=NO_SLEEP)
    orders = trader.rebalance(majors_data, 10_000.0)

    assert orders, "expected at least one rebalance leg"
    assert trader.last_fills["maker"] == 0.0
    assert trader.last_fills["taker"] == pytest.approx(_ordered_size(orders))
    assert len(trader.last_fills["legs"]) == len(orders)
    assert all(leg["taker_filled"] > 0 for leg in trader.last_fills["legs"])
    # No passive orders were ever placed on the default path.
    assert broker.limits == []
    assert len(broker.market_orders) == len(orders)


def test_maker_first_full_fill_is_all_maker(majors_data):
    """When the passive limit fills completely, the whole book is captured as a
    maker — no market order crosses the spread."""
    broker = MakerBroker(10_000.0, fill_ratio=1.0)
    trader = TsmomTrader(
        broker, execute=True, params=_params(), maker_first=True, sleep_fn=NO_SLEEP
    )
    orders = trader.rebalance(majors_data, 10_000.0)

    assert orders
    assert trader.last_fills["maker"] == pytest.approx(_ordered_size(orders))
    assert trader.last_fills["taker"] == pytest.approx(0.0)
    # Nothing crossed the spread; every leg rested as a maker at least once.
    assert broker.market_orders == []
    assert all(leg["maker_filled"] > 0 for leg in trader.last_fills["legs"])
    assert all(leg["attempts"] >= 1 for leg in trader.last_fills["legs"])


@pytest.mark.parametrize("reject", [False, True])
def test_maker_first_no_fill_falls_back_to_taker(majors_data, reject):
    """A limit that never fills (rests-but-unfilled, or PostOnly-rejected) must
    still bring the book to target via the taker fallback — a leg can never
    silently drift from target."""
    broker = MakerBroker(10_000.0, fill_ratio=0.0, reject_limits=reject)
    trader = TsmomTrader(
        broker,
        execute=True,
        params=_params(),
        maker_first=True,
        maker_attempts=3,
        sleep_fn=NO_SLEEP,
    )
    orders = trader.rebalance(majors_data, 10_000.0)

    assert orders
    assert trader.last_fills["maker"] == pytest.approx(0.0)
    assert trader.last_fills["taker"] == pytest.approx(_ordered_size(orders))
    # The taker fallback ran for every leg, tagged as the budget-exhausted cross.
    assert len(broker.market_orders) == len(orders)
    assert all(leg["crossed_reason"] == "budget_exhausted" for leg in trader.last_fills["legs"])


def test_maker_first_partial_fill_splits_and_reconciles(majors_data):
    """A partial maker fill captures what it can passively and crosses the rest;
    maker + taker must reconcile exactly to the planned book size."""
    broker = MakerBroker(10_000.0, fill_ratio=0.5)
    trader = TsmomTrader(
        broker,
        execute=True,
        params=_params(),
        maker_first=True,
        maker_attempts=3,
        sleep_fn=NO_SLEEP,
    )
    orders = trader.rebalance(majors_data, 10_000.0)

    assert orders
    maker, taker = trader.last_fills["maker"], trader.last_fills["taker"]
    assert maker > 0, "some volume should have filled passively"
    assert taker > 0, "the unfilled remainder should have crossed as a taker"
    # No volume is lost or double-counted: the fills sum to the planned book.
    assert maker + taker == pytest.approx(_ordered_size(orders))
    # Per-leg, the parts also reconcile to that leg's target.
    for leg in trader.last_fills["legs"]:
        assert leg["maker_filled"] + leg["taker_filled"] == pytest.approx(leg["target_contracts"])
        assert math.isfinite(leg["maker_filled"]) and math.isfinite(leg["taker_filled"])
