"""Edge-guard coverage for analysis/dashboard_analytics.py — the no-overlap
panel error (and its passthrough via attribution), the empty-equity drawdown
guard, and the zero-base buy-and-hold normalisation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from analysis.dashboard_analytics import (
    attribution,
    book_panel,
    buy_and_hold,
    drawdown_periods,
)
from strategy.tsmom import TsmomParams

P = TsmomParams(lookback=24, vol_window=24, rebalance=1)


def _df(start, n=400, seed=0):
    idx = pd.date_range(start, periods=n, freq="1h", tz="UTC")
    rng = np.random.default_rng(seed)
    close = 100 * np.cumprod(1 + rng.normal(0, 0.01, n))
    return pd.DataFrame({"close": close}, index=idx)


def test_book_panel_no_overlap_errors():
    # Two legs on disjoint timelines → no common bars → explicit error.
    data = {"A": _df("2022-01-01", seed=1), "B": _df("2023-06-01", seed=2)}
    assert "error" in book_panel(data, P)


def test_attribution_passes_through_panel_error():
    data = {"A": _df("2022-01-01", seed=1), "B": _df("2023-06-01", seed=2)}
    out = attribution(data, P)
    assert "error" in out  # propagated from book_panel


def test_drawdown_periods_empty_equity_returns_empty():
    assert drawdown_periods(pd.Series([], dtype=float)) == []


def test_buy_and_hold_zero_base_returns_zeros():
    # A leading zero close → base is 0 → the function returns an all-zero curve
    # instead of dividing by zero.
    idx = pd.date_range("2024-01-01", periods=3, freq="1h", tz="UTC")
    close = pd.Series([0.0, 1.0, 2.0], index=idx)
    bh = buy_and_hold(close, idx, initial_equity=100.0)
    assert (bh == 0.0).all()
    assert len(bh) == 3


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__, "-v"]))
