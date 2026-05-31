"""
Tests for the TSMOM universe-study runner (run_tsmom_universe.py).

Covers the pure statistics helpers (sign test, across-fold t-ratio, annualised
Sharpe) and — most importantly — the LEAK-FREE guarantee of the walk-forward
book builder: the asset-selection callback must only ever see *past* bars.
"""
import math

import numpy as np
import pandas as pd
import pytest

import run_tsmom_universe as U


# ── sign test ────────────────────────────────────────────────────────────────

def test_sign_test_all_positive():
    k, n, p = U.sign_test([0.1] * 6)
    assert (k, n) == (6, 6)
    assert p == pytest.approx(1 / 64)  # (1/2)^6


def test_sign_test_half_positive_not_significant():
    k, n, p = U.sign_test([1, 1, 1, -1, -1, -1])
    assert k == 3 and n == 6
    assert p > 0.05


def test_sign_test_empty():
    assert U.sign_test([]) == (0, 0, 1.0)


def test_sign_test_rejects_non_finite_returns():
    with pytest.raises(ValueError, match="finite"):
        U.sign_test([0.1, float("nan")])


# ── across-fold t-ratio ──────────────────────────────────────────────────────

def test_tstat_zero_variance_is_zero():
    mean, t = U.tstat([0.5, 0.5, 0.5])
    assert mean == pytest.approx(0.5)
    assert t == 0.0  # no dispersion → undefined → 0 by convention


def test_tstat_positive_mean_positive_t():
    mean, t = U.tstat([0.2, 0.4, 0.6, 0.8])
    assert mean > 0 and t > 0


def test_tstat_empty():
    assert U.tstat([]) == (0.0, 0.0)


def test_tstat_rejects_non_finite_sharpes():
    with pytest.raises(ValueError, match="finite"):
        U.tstat([0.1, float("nan")])


# ── annualised Sharpe ────────────────────────────────────────────────────────

def test_sharpe_ignores_flat_bars_and_is_positive_on_drift():
    # Steady positive returns with a few flat (zero) bars interleaved.
    net = pd.Series([0.0, 0.01, 0.0, 0.012, 0.011, 0.0, 0.009])
    assert U.sharpe(net, ann=24 * 365) > 0


def test_sharpe_zero_when_all_flat():
    assert U.sharpe(pd.Series([0.0, 0.0, 0.0]), ann=24 * 365) == 0.0


def test_sharpe_rejects_non_finite_returns():
    with pytest.raises(ValueError, match="finite"):
        U.sharpe(pd.Series([0.0, float("nan")]), ann=24 * 365)


# ── leak-free walk-forward ───────────────────────────────────────────────────

def _toy_nets(n=1200):
    idx = pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")
    rng = np.random.default_rng(0)
    return {
        "A": pd.Series(rng.normal(0.0002, 0.01, n), index=idx),
        "B": pd.Series(rng.normal(-0.0001, 0.01, n), index=idx),
    }, idx


def test_book_walkforward_selector_sees_only_past():
    nets, idx = _toy_nets()
    folds = 6
    bounds = [int(len(idx) * k / folds) for k in range(folds + 1)]
    seen_ends = []

    def spy_select(past):
        # Record the last timestamp the selector was allowed to see this fold.
        seen_ends.append(None if len(past) == 0 else past[-1])
        return list(nets.keys())

    U.book_walkforward(nets, idx, folds, 24 * 365, spy_select)

    # For every fold i>0 the selector's last visible bar must be strictly before
    # that fold's first traded bar (no peeking into the evaluation window).
    for i in range(1, folds):
        fold_start = idx[bounds[i]]
        assert seen_ends[i] is not None
        assert seen_ends[i] < fold_start


def test_book_walkforward_empty_selection_falls_back_to_full():
    nets, idx = _toy_nets()
    # A selector that always returns [] must not crash and must trade something.
    sh, rets, sizes = U.book_walkforward(nets, idx, 4, 24 * 365, lambda past: [])
    assert sizes and all(s == len(nets) for s in sizes)


def test_book_walkforward_returns_one_entry_per_fold():
    nets, idx = _toy_nets()
    sh, rets, sizes = U.book_walkforward(nets, idx, 5, 24 * 365,
                                         lambda past: list(nets.keys()))
    assert len(sh) == len(rets) == len(sizes) == 5
