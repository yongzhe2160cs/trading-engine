"""
Tests for the TSMOM recent-holdout helpers (run_tsmom_holdout.py).

Covers the window-slicing / return / drawdown math on synthetic series (no real
data dependency). The TSMOM backtest itself is covered in test_tsmom.py.
"""

import numpy as np
import pandas as pd
import pytest

import run_tsmom_holdout as H


def _series(values, periods=None):
    n = len(values)
    idx = pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")
    return pd.Series(np.asarray(values, dtype=float), index=idx)


def test_window_stats_compounds_return():
    # Three +10% bars → (1.1)^3 - 1 = 0.331.
    s = _series([0.1, 0.1, 0.1])
    ret, dd, w = H._window_stats(s, s.index[0])
    assert ret == pytest.approx(0.331, rel=1e-9)
    assert len(w) == 3


def test_window_stats_drawdown_is_negative_after_loss():
    s = _series([0.2, -0.5, 0.0])  # up then a big down
    ret, dd, w = H._window_stats(s, s.index[0])
    assert dd < 0
    # peak equity 1.2, trough 0.6 → drawdown -0.5.
    assert dd == pytest.approx(-0.5, rel=1e-9)


def test_window_stats_respects_start_cutoff():
    s = _series([0.1] * 10)
    # Start at the 6th bar → only 5 bars counted.
    ret, dd, w = H._window_stats(s, s.index[5])
    assert len(w) == 5
    assert ret == pytest.approx((1.1**5) - 1, rel=1e-9)


def test_book_and_bh_shapes_align():
    # Two toy assets → book (TSMOM net) and bh (basket pct-change) share an index.
    n = 2000
    idx = pd.date_range("2021-01-01", periods=n, freq="1h", tz="UTC")
    rng = np.random.default_rng(0)
    data = {
        "BTC_USDT_USDT": pd.DataFrame(
            {"close": 100 * np.exp(np.cumsum(rng.normal(0.0002, 0.01, n)))}, index=idx
        ),
        "ETH_USDT_USDT": pd.DataFrame(
            {"close": 100 * np.exp(np.cumsum(rng.normal(0.0001, 0.012, n)))}, index=idx
        ),
    }
    book, bh = H._book_and_bh(data, 5.5, 5.0, 1.0)
    assert book.index.equals(bh.index)
    assert len(book) > 0
