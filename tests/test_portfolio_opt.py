"""
Tests for analysis/portfolio_opt.py — optimal portfolio construction.

Covers: weight validity (sum-to-1, box), risk-parity / min-variance behaviour,
the turnover penalty, Kelly formulae, the weighted-backtest cost model, and —
most importantly — that every weighting scheme is LEAK-FREE (a future return
cannot change a past weight).
"""

import numpy as np
import pandas as pd
import pytest

from analysis.portfolio_opt import (
    sleeve_returns,
    build_weights,
    backtest_weighted,
    kelly_fraction,
    kelly_leverage_series,
    book_metrics,
    _inverse_vol,
)
from strategy.tsmom import TsmomParams

# ── fixtures: synthetic multi-asset return frame ────────────────────────────


def _ret_frame(n=3000, seed=0):
    """Three return streams with deliberately different vols and a positive
    drift, on an hourly index."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2022-01-01", periods=n, freq="1h", tz="UTC")
    cols = {
        "A": 0.0002 + 0.004 * rng.standard_normal(n),  # low vol
        "B": 0.0002 + 0.010 * rng.standard_normal(n),  # mid vol
        "C": 0.0002 + 0.020 * rng.standard_normal(n),  # high vol
    }
    return pd.DataFrame(cols, index=idx)


# ── weight validity ─────────────────────────────────────────────────────────


@pytest.mark.parametrize("scheme", ["equal", "inverse_vol", "risk_parity", "min_variance", "mvo"])
def test_weights_sum_to_one_and_nonneg(scheme):
    rets = _ret_frame()
    W = build_weights(rets, scheme, window=500, rebalance=24, w_max=0.6)
    assert W.shape == rets.shape
    sums = W.sum(axis=1)
    assert np.allclose(sums.values, 1.0, atol=1e-6)
    assert (W.values >= -1e-9).all()


@pytest.mark.parametrize("scheme", ["min_variance", "mvo"])
def test_max_weight_cap_enforced_for_mvo(scheme):
    # The max-weight cap is an MVO constraint (the brief: "constrain max weight
    # per asset"). Risk parity / equal weight are uncapped by definition.
    rets = _ret_frame()
    W = build_weights(rets, scheme, window=500, rebalance=24, w_max=0.5)
    assert (W.values <= 0.5 + 1e-6).all()


def test_unknown_scheme_raises():
    with pytest.raises(ValueError):
        build_weights(_ret_frame(500), "nope")


# ── risk parity / min variance behaviour ────────────────────────────────────


def test_inverse_vol_overweights_low_vol():
    rets = _ret_frame()
    W = build_weights(rets, "inverse_vol", window=500, rebalance=24)
    # A (lowest vol) should carry more weight than C (highest vol) on average.
    avg = W.mean()
    assert avg["A"] > avg["B"] > avg["C"]


def test_inverse_vol_unit():
    # window with vols ~ [1, 2, 4] → inverse-vol weights ~ [4,2,1]/7
    win = np.column_stack(
        [
            np.array([1.0, -1.0, 1.0, -1.0]),  # std 1
            np.array([2.0, -2.0, 2.0, -2.0]),  # std 2
            np.array([4.0, -4.0, 4.0, -4.0]),  # std 4
        ]
    )
    w = _inverse_vol(win, last=None)
    assert np.isclose(w.sum(), 1.0)
    assert w[0] > w[1] > w[2]
    np.testing.assert_allclose(w, np.array([4, 2, 1]) / 7.0, atol=1e-9)


def test_min_variance_lowers_realised_variance():
    rets = _ret_frame()
    W_eq = build_weights(rets, "equal", window=500, rebalance=24)
    W_mv = build_weights(rets, "min_variance", window=500, rebalance=24, w_max=1.0)
    eq = backtest_weighted(rets, W_eq, cost_bps=0.0)["net_returns"]
    mv = backtest_weighted(rets, W_mv, cost_bps=0.0)["net_returns"]
    # min-variance must not have HIGHER realised variance than equal weight.
    assert mv.var() <= eq.var() * 1.05


def test_min_variance_tilts_to_low_vol_asset():
    rets = _ret_frame()
    W = build_weights(rets, "min_variance", window=500, rebalance=24, w_max=1.0)
    avg = W.mean()
    assert avg["A"] > avg["C"]  # lowest-vol asset gets the most weight


# ── turnover penalty ────────────────────────────────────────────────────────


def test_turnover_penalty_reduces_weight_turnover():
    rets = _ret_frame()
    W_mv = build_weights(rets, "min_variance", window=500, rebalance=24, w_max=0.6)
    W_to = build_weights(
        rets, "min_variance", window=500, rebalance=24, w_max=0.6, turnover_lambda=0.05
    )
    t_mv = W_mv.diff().abs().sum(axis=1).mean()
    t_to = W_to.diff().abs().sum(axis=1).mean()
    assert t_to <= t_mv  # penalty should not INCREASE turnover
    assert t_to < t_mv * 0.99  # and should measurably reduce it


# ── Kelly ───────────────────────────────────────────────────────────────────


def test_kelly_bernoulli_known_case():
    # Construct returns with win rate 0.6 and payoff ratio 2.0:
    #   6 wins of +2, 4 losses of -1  →  f* = 0.6 - 0.4/2 = 0.4
    r = pd.Series([2.0] * 6 + [-1.0] * 4)
    k = kelly_fraction(r)
    assert np.isclose(k["win_rate"], 0.6)
    assert np.isclose(k["payoff_ratio"], 2.0)
    assert np.isclose(k["kelly_bernoulli"], 0.4)


def test_kelly_leverage_positive_for_positive_edge():
    rng = np.random.default_rng(1)
    r = pd.Series(0.001 + 0.01 * rng.standard_normal(2000))  # positive drift
    k = kelly_fraction(r)
    assert k["kelly_leverage"] > 0
    assert np.isclose(k["half_kelly_leverage"], 0.5 * k["kelly_leverage"])


def test_kelly_fraction_empty():
    k = kelly_fraction(pd.Series([], dtype=float))
    assert k["n"] == 0 and k["kelly_leverage"] == 0.0


def test_kelly_leverage_series_causal_and_capped():
    rets = _ret_frame()
    base = rets.mean(axis=1)
    L = kelly_leverage_series(base, window=500, rebalance=24, cap=3.0)
    assert (L >= 0).all() and (L <= 3.0 + 1e-9).all()
    assert len(L) == len(base)


# ── weighted backtest / cost model ──────────────────────────────────────────


def test_equal_weight_reproduces_mean_no_cost():
    rets = _ret_frame()
    W = build_weights(rets, "equal", window=500, rebalance=24)
    m = backtest_weighted(rets, W, cost_bps=0.0)
    # constant equal weights → portfolio == row mean, zero weight turnover
    np.testing.assert_allclose(m["net_returns"].values, rets.mean(axis=1).values, atol=1e-12)
    assert m["avg_weight_turnover"] == pytest.approx(0.0, abs=1e-12)


def test_cost_drags_return():
    rets = _ret_frame()
    W = build_weights(rets, "min_variance", window=500, rebalance=24)
    free = backtest_weighted(rets, W, cost_bps=0.0)
    paid = backtest_weighted(rets, W, cost_bps=10.5)
    assert paid["total_return"] < free["total_return"]


def test_book_metrics_keys():
    r = pd.Series(np.r_[np.full(100, 0.001), np.full(100, -0.0005)])
    m = book_metrics(r)
    for key in ("sharpe", "sortino", "max_drawdown", "total_return", "cagr"):
        assert key in m


# ── LEAK-FREE property (the load-bearing test) ──────────────────────────────


@pytest.mark.parametrize("scheme", ["inverse_vol", "min_variance"])
def test_weights_are_leak_free(scheme):
    """Perturbing a FUTURE return must not change any weight at or before that
    bar. If an estimator peeked ahead, the early weights would move."""
    rets = _ret_frame(n=2000, seed=5)
    W1 = build_weights(rets, scheme, window=400, rebalance=24, w_max=0.6)

    t_break = 1500
    perturbed = rets.copy()
    perturbed.iloc[t_break:] *= 5.0  # blow up everything from t_break on
    W2 = build_weights(perturbed, scheme, window=400, rebalance=24, w_max=0.6)

    # All weights strictly BEFORE t_break must be identical (a weight at bar t is
    # fit on rets[t-window:t], which never reaches t_break for t <= t_break).
    pd.testing.assert_frame_equal(W1.iloc[:t_break], W2.iloc[:t_break])


def test_kelly_leverage_is_leak_free():
    base = _ret_frame(n=2000, seed=6).mean(axis=1)
    L1 = kelly_leverage_series(base, window=400, rebalance=24)
    t_break = 1500
    pert = base.copy()
    pert.iloc[t_break:] += 0.5
    L2 = kelly_leverage_series(pert, window=400, rebalance=24)
    pd.testing.assert_series_equal(L1.iloc[:t_break], L2.iloc[:t_break])


# ── integration with real-shaped OHLCV via tsmom sleeves ────────────────────


def test_sleeve_returns_aligns(monkeypatch):
    # Build two tiny OHLCV frames and confirm sleeve_returns aligns them.
    idx = pd.date_range("2023-01-01", periods=2000, freq="1h", tz="UTC")
    rng = np.random.default_rng(3)

    def ohlcv(seed):
        r = rng.standard_normal(2000) * 0.01
        close = 100 * np.exp(np.cumsum(r))
        return pd.DataFrame(
            {
                "open": close,
                "high": close * 1.001,
                "low": close * 0.999,
                "close": close,
                "volume": 1000.0,
            },
            index=idx,
        )

    data = {"X": ohlcv(1), "Y": ohlcv(2)}
    frame = sleeve_returns(data, TsmomParams(lookback=168, vol_window=168, rebalance=24))
    assert list(frame.columns) == ["X", "Y"]
    assert len(frame) == 2000
    assert frame.isna().sum().sum() == 0
