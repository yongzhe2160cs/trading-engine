"""Unit tests for the TSMOM internals that the headline strategy tests don't
reach: the multi-scale vol estimator, the decay-weighted trailing-momentum
variant, and the diversified equal-capital portfolio backtest.

These are the experimental knobs (multiscale / decay) plus the portfolio path —
all causal and deterministic, exercised here directly with seeded series.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from strategy.tsmom import (
    TsmomParams,
    _trailing_momentum,
    backtest_tsmom_portfolio,
    multiscale_vol,
    realised_vol,
)

ANN = 24 * 365


def _close(n=400, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")
    return pd.Series(100.0 * np.cumprod(1.0 + rng.normal(0, 0.01, n)), index=idx)


# ── multiscale_vol ───────────────────────────────────────────────────────────


def test_multiscale_single_scale_equals_realised_vol():
    # Per the docstring, scales=(1,) reduces bit-for-bit to realised_vol.
    close = _close()
    mv = multiscale_vol(close, window=48, scales=(1,), bars_per_year=ANN)
    rv = realised_vol(close, 48, ANN)
    pd.testing.assert_series_equal(mv, rv)


def test_multiscale_multi_scale_is_positive_and_finite():
    close = _close(seed=3)
    mv = multiscale_vol(close, window=48, scales=(1, 6, 24), bars_per_year=ANN)
    valid = mv.dropna()
    assert len(valid) > 0
    assert (valid > 0).all()
    assert np.isfinite(valid).all()


# ── _trailing_momentum ───────────────────────────────────────────────────────


def test_trailing_momentum_baseline_is_endpoint_log_return():
    close = _close(seed=1)
    lookback, skip = 24, 0
    mom = _trailing_momentum(close, lookback, skip, decay_halflife=None)
    expected = np.log(close).shift(skip) - np.log(close).shift(skip + lookback)
    pd.testing.assert_series_equal(mom, expected)


def test_trailing_momentum_decay_sign_tracks_trend():
    # On a clean uptrend the decay-weighted momentum is positive (and on a
    # downtrend, negative) — the sign is what the strategy consumes.
    up = pd.Series(np.linspace(100, 200, 200), index=pd.RangeIndex(200))
    down = pd.Series(np.linspace(200, 100, 200), index=pd.RangeIndex(200))
    mom_up = _trailing_momentum(up, lookback=48, skip=0, decay_halflife=12.0)
    mom_down = _trailing_momentum(down, lookback=48, skip=0, decay_halflife=12.0)
    assert mom_up.iloc[-1] > 0
    assert mom_down.iloc[-1] < 0


def test_trailing_momentum_long_halflife_approaches_endpoint_sign():
    # As the half-life grows the decay weights flatten toward uniform, so the
    # sign converges to the plain endpoint return's sign.
    close = _close(seed=2)
    baseline = _trailing_momentum(close, 48, 0, decay_halflife=None)
    decayed = _trailing_momentum(close, 48, 0, decay_halflife=1e6)
    # Compare on the warmed-up tail where both are defined.
    b, d = baseline.iloc[60:], decayed.iloc[60:]
    assert (np.sign(b) == np.sign(d)).mean() > 0.95


# ── backtest_tsmom_portfolio ─────────────────────────────────────────────────


def _trend_df(start, end, n=600, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")
    drift = np.linspace(start, end, n)
    noise = np.cumsum(rng.normal(0, 0.05, n))
    return pd.DataFrame({"close": drift + noise}, index=idx)


def test_portfolio_backtest_returns_expected_metric_keys():
    p = TsmomParams(lookback=48, vol_window=48, rebalance=1)
    data = {
        "BTC": _trend_df(100, 180, seed=1),
        "ETH": _trend_df(100, 170, seed=2),
        "SOL": _trend_df(100, 160, seed=3),
    }
    res = backtest_tsmom_portfolio(data, p, fee_bps=0, slippage_bps=0)
    for k in (
        "total_return",
        "cagr",
        "sharpe",
        "sortino",
        "max_drawdown",
        "calmar",
        "n_assets",
        "avg_pairwise_corr",
        "total_bars",
        "final_equity",
        "equity_curve",
        "per_asset_returns",
    ):
        assert k in res
    assert res["n_assets"] == 3
    assert isinstance(res["equity_curve"], pd.Series)
    assert res["per_asset_returns"].shape[1] == 3
    assert np.isfinite(res["sharpe"])


def test_portfolio_backtest_errors_on_no_overlap():
    # Two assets on disjoint timelines → no common bars → explicit error dict.
    a = pd.DataFrame(
        {"close": np.linspace(100, 200, 300)},
        index=pd.date_range("2024-01-01", periods=300, freq="1h", tz="UTC"),
    )
    b = pd.DataFrame(
        {"close": np.linspace(100, 200, 300)},
        index=pd.date_range("2025-01-01", periods=300, freq="1h", tz="UTC"),
    )
    res = backtest_tsmom_portfolio({"A": a, "B": b}, TsmomParams(lookback=48, vol_window=48))
    assert "error" in res


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
