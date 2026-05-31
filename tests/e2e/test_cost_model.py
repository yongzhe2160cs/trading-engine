"""
E2E #12 — Transaction-cost & funding integration in the backtest.

A backtest that ignores costs lies about the edge. This checks the cost model is
actually wired through the TSMOM backtest: fees, slippage and funding each drag
returns *monotonically* (more cost → less money), the drag is reported, and a
zero-cost run is the strict upper bound.
"""

from __future__ import annotations

import numpy as np

from strategy.tsmom import TsmomParams, backtest_tsmom
from tests.e2e.synth import make_ohlcv


def _params():
    return TsmomParams(lookback=168, vol_window=168, target_vol=0.20, max_leverage=2.0)


def _run(df, **costs):
    return backtest_tsmom(df, _params(), **costs)


def test_fees_reduce_returns_monotonically():
    df = make_ohlcv(2000, start=20_000.0, trend=0.0005, vol=0.007, seed=42)
    free = _run(df, fee_bps=0.0, slippage_bps=0.0, funding_bps=0.0)
    cheap = _run(df, fee_bps=2.0, slippage_bps=1.0, funding_bps=0.0)
    pricey = _run(df, fee_bps=10.0, slippage_bps=5.0, funding_bps=0.0)

    assert free["final_equity"] >= cheap["final_equity"] >= pricey["final_equity"]
    assert free["total_return"] >= cheap["total_return"] >= pricey["total_return"]
    # The zero-cost run must report (essentially) no cost drag.
    assert abs(free["total_cost_drag"]) < 1e-6


def test_funding_drag_is_applied():
    df = make_ohlcv(2000, start=20_000.0, trend=0.0005, vol=0.007, seed=7)
    no_funding = _run(df, fee_bps=0.0, slippage_bps=0.0, funding_bps=0.0)
    with_funding = _run(df, fee_bps=0.0, slippage_bps=0.0, funding_bps=3.0)

    # Paying funding can only lower the final equity, and the drag is recorded.
    assert with_funding["final_equity"] <= no_funding["final_equity"]
    assert with_funding["total_funding_drag"] > 0
    assert abs(no_funding["total_funding_drag"]) < 1e-9


def test_costs_do_not_break_finiteness_or_curve():
    df = make_ohlcv(1500, start=20_000.0, trend=0.0004, vol=0.006, seed=11)
    r = _run(df, fee_bps=7.5, slippage_bps=3.0, funding_bps=1.0)
    assert np.isfinite(r["sharpe"]) and np.isfinite(r["total_return"])
    assert r["final_equity"] > 0
    assert len(r["equity_curve"]) > 0
