"""
E2E #2 — Live signal pipeline.

Load data → compute the live TSMOM target → turn it into a concrete rebalance
plan via ``TsmomTrader`` → assert the plan is valid: correct assets, position
signs that match the signal, sizes that scale with equity, and no NaNs. No
exchange is touched — the broker is an in-memory double starting flat.
"""

from __future__ import annotations

import math

import numpy as np

from execution.broker import PositionStatus
from live.tsmom_trader import TsmomTrader
from strategy.tsmom import TsmomParams, latest_target_positions
from tests.e2e.synth import FakeBroker, exchange_symbol, make_ohlcv


def _params():
    # Short windows so the seeded series has plenty of in-market bars.
    return TsmomParams(lookback=168, vol_window=168, target_vol=0.20, max_leverage=1.0, rebalance=24)


def test_live_signal_is_well_formed(majors_data):
    """The per-asset live target must be finite, signed, and timestamped."""
    targets = latest_target_positions(majors_data, _params())
    assert set(targets) == set(majors_data)
    for sym, t in targets.items():
        assert -1.0 <= t["direction"] <= 1.0
        assert t["weight"] >= 0
        assert math.isfinite(t["position"])
        assert math.isfinite(t["vol"])
        # direction and position must agree in sign (position = direction*weight)
        if abs(t["position"]) > 1e-9:
            assert np.sign(t["position"]) == np.sign(t["direction"])
        assert t["asof"] is not None


def test_rebalance_plan_matches_signal(majors_data):
    """From a flat book, the plan's order side per asset must match the live
    signal's direction, and the planned assets must be exactly the book's."""
    trader = TsmomTrader(FakeBroker(10_000.0), execute=False, params=_params())
    targets = latest_target_positions(majors_data, _params())

    orders = trader.plan(majors_data, 10_000.0)
    planned = {o.symbol for o in orders}
    # Every order targets a known exchange symbol of the universe.
    universe = {exchange_symbol(s) for s in majors_data}
    assert planned <= universe

    by_symbol = {o.symbol: o for o in orders}
    for data_sym, t in targets.items():
        ex_sym = exchange_symbol(data_sym)
        if abs(t["position"]) < 1e-9:
            continue  # flat target → may legitimately produce no order
        # From flat, a long target must be a "buy", a short target a "sell".
        order = by_symbol.get(ex_sym)
        assert order is not None, f"expected an order for {ex_sym}"
        expected_side = "buy" if t["position"] > 0 else "sell"
        assert order.side == expected_side
        assert order.size > 0 and math.isfinite(order.size)
        # current is 0 from a flat book; target sign matches the signal.
        assert order.current_contracts == 0
        assert np.sign(order.target_contracts) == np.sign(t["position"])


def test_plan_has_no_nans_and_scales_with_equity(majors_data):
    """Doubling equity doubles every target/size; nothing is NaN."""
    trader = TsmomTrader(FakeBroker(10_000.0), execute=False, params=_params())
    small = {o.symbol: o for o in trader.plan(majors_data, 10_000.0)}
    big = {o.symbol: o for o in trader.plan(majors_data, 20_000.0)}

    assert small and big
    assert set(small) == set(big)
    for sym, o in small.items():
        assert math.isfinite(o.size) and math.isfinite(o.target_contracts)
        # Target exposure is linear in equity.
        assert big[sym].target_contracts == \
            __import__("pytest").approx(2 * o.target_contracts, rel=1e-6)


def test_executed_plan_opens_the_book(majors_data):
    """With execute=True the plan submits market orders and the broker book ends
    up holding exactly the planned targets (full integration through fills)."""
    broker = FakeBroker(10_000.0)
    trader = TsmomTrader(broker, execute=True, params=_params())
    orders = trader.rebalance(majors_data, 10_000.0)

    assert len(broker.market_orders) == len(orders) > 0
    # Re-planning against the now-open book yields no further orders (converged).
    residual = trader.plan(majors_data, 10_000.0)
    assert residual == [], f"book did not converge, residual={residual}"
    # Every opened position is queryable and OPEN.
    for o in orders:
        assert broker.get_position_state(o.symbol).status == PositionStatus.OPEN
