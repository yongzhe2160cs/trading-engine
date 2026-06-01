"""Tests for ewma_vol() in strategy/tsmom.py and its TsmomParams integration."""

from __future__ import annotations

import math
import pytest
import numpy as np
import pandas as pd

from strategy.tsmom import TsmomParams, ewma_vol, realised_vol, tsmom_signals


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _const_price(n: int = 100, val: float = 100.0) -> pd.Series:
    return pd.Series([val] * n, index=pd.date_range("2024-01-01", periods=n, freq="h"))


def _trend_price(n: int = 200, drift: float = 0.001, seed: int = 0) -> pd.Series:
    rng = np.random.default_rng(seed)
    log_ret = rng.normal(drift, 0.02, n)
    prices = 100.0 * np.exp(np.cumsum(log_ret))
    return pd.Series(prices, index=pd.date_range("2024-01-01", periods=n, freq="h"))


# ---------------------------------------------------------------------------
# ewma_vol function
# ---------------------------------------------------------------------------

class TestEwmaVol:
    def test_returns_series_aligned_to_close(self):
        close = _trend_price()
        v = ewma_vol(close, lam=0.94, bars_per_year=8760)
        assert len(v) == len(close)
        assert (v.index == close.index).all()

    def test_nonnegative_values(self):
        close = _trend_price(n=300)
        v = ewma_vol(close, lam=0.94, bars_per_year=8760)
        valid = v.dropna()
        assert (valid >= 0).all()

    def test_constant_price_vol_is_zero(self):
        """Constant prices → zero log returns → zero EWMA vol."""
        close = _const_price(n=100, val=100.0)
        v = ewma_vol(close, lam=0.94, bars_per_year=8760)
        valid = v.dropna()
        # Element-wise tolerance check: `Series == pytest.approx(scalar)` does
        # not evaluate element-wise (pandas intercepts `==`, the approx fallback
        # collapses to a single bool), so compare magnitudes directly.
        assert (valid.abs() <= 1e-10).all()

    def test_no_lookahead(self):
        """EWMA vol at bar t must not use return at bar t.

        Inject a spike at bar 50; vol estimate at bar 50 must be pre-spike.
        """
        n = 100
        close = _trend_price(n=n)
        # Replace bar 50 with a huge spike
        spike = close.copy()
        spike.iloc[50] = spike.iloc[49] * 100.0
        v_spike = ewma_vol(spike, lam=0.94, bars_per_year=8760)
        # At bar 50 itself, the vol is based on r²[49] (pre-spike) not r²[50]
        # The spike at bar 50 only affects vol from bar 51 onwards
        v_base = ewma_vol(close, lam=0.94, bars_per_year=8760)
        # vol[50] should be same as without spike (spike not yet incorporated)
        assert v_spike.iloc[50] == pytest.approx(v_base.iloc[50], rel=1e-6)
        # vol[51] should differ (spike is now in the EWMA)
        if not math.isnan(v_spike.iloc[51]) and not math.isnan(v_base.iloc[51]):
            assert v_spike.iloc[51] != pytest.approx(v_base.iloc[51], rel=0.01)

    def test_higher_vol_input_gives_higher_estimate(self):
        rng = np.random.default_rng(0)
        n = 500
        low_ret = rng.normal(0.0, 0.01, n)
        high_ret = rng.normal(0.0, 0.05, n)
        low_prices = pd.Series(100.0 * np.exp(np.cumsum(low_ret)),
                               index=pd.date_range("2024-01-01", periods=n, freq="h"))
        high_prices = pd.Series(100.0 * np.exp(np.cumsum(high_ret)),
                                index=pd.date_range("2024-01-01", periods=n, freq="h"))
        v_low = ewma_vol(low_prices, lam=0.94, bars_per_year=8760).dropna().mean()
        v_high = ewma_vol(high_prices, lam=0.94, bars_per_year=8760).dropna().mean()
        assert v_high > v_low

    def test_higher_lambda_smoother_response(self):
        """Higher λ → more weight on history → slower response to a shock."""
        rng = np.random.default_rng(42)
        n = 300
        prices = pd.Series(100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.02, n))),
                           index=pd.date_range("2024-01-01", periods=n, freq="h"))
        v_94 = ewma_vol(prices, lam=0.94, bars_per_year=8760)
        v_97 = ewma_vol(prices, lam=0.97, bars_per_year=8760)
        # Higher λ → less variance in vol estimates (smoother)
        assert v_97.dropna().std() < v_94.dropna().std()

    def test_min_periods_nan_before_threshold(self):
        close = _trend_price(n=50)
        v = ewma_vol(close, lam=0.94, bars_per_year=8760, min_periods=10)
        # First 10 values should be NaN
        assert v.iloc[:10].isna().all()

    def test_annualisation(self):
        """EWMA vol scaled by sqrt(bars_per_year): higher bpy → higher estimate."""
        close = _trend_price(n=300)
        v_daily = ewma_vol(close, lam=0.94, bars_per_year=365)
        v_hourly = ewma_vol(close, lam=0.94, bars_per_year=8760)
        # Hourly annualisation should give ~sqrt(24) * daily
        ratio = (v_hourly.dropna() / v_daily.dropna().replace(0, np.nan)).dropna()
        expected = math.sqrt(8760 / 365)
        assert ratio.mean() == pytest.approx(expected, rel=0.01)


# ---------------------------------------------------------------------------
# TsmomParams vol_estimator integration
# ---------------------------------------------------------------------------

class TestTsmomParamsVolEstimator:
    def test_default_is_realised(self):
        p = TsmomParams()
        assert p.vol_estimator == "realised"
        assert p.ewma_lam == pytest.approx(0.94)

    def test_ewma_param_stored(self):
        p = TsmomParams(vol_estimator="ewma", ewma_lam=0.97)
        assert p.vol_estimator == "ewma"
        assert p.ewma_lam == pytest.approx(0.97)

    def test_tsmom_signals_ewma_runs(self):
        close = _trend_price(n=300)
        df = close.to_frame(name="close")
        params = TsmomParams(
            lookback=30,
            vol_window=20,
            rebalance=1,
            bars_per_year=8760,
            vol_estimator="ewma",
            ewma_lam=0.94,
        )
        sigs = tsmom_signals(df, params)
        assert "position" in sigs.columns
        # Should have some non-zero positions after warmup
        assert sigs["position"].abs().sum() > 0

    def test_tsmom_signals_realised_unchanged(self):
        """vol_estimator='realised' must produce identical output to baseline."""
        close = _trend_price(n=300)
        df = close.to_frame(name="close")
        params_default = TsmomParams(lookback=30, vol_window=20, bars_per_year=8760)
        params_explicit = TsmomParams(
            lookback=30, vol_window=20, bars_per_year=8760, vol_estimator="realised"
        )
        sigs_a = tsmom_signals(df, params_default)
        sigs_b = tsmom_signals(df, params_explicit)
        pd.testing.assert_series_equal(
            sigs_a["position"], sigs_b["position"], check_names=False
        )

    def test_ewma_and_realised_positions_differ(self):
        """EWMA vol should produce different positions than trailing realised."""
        close = _trend_price(n=500)
        df = close.to_frame(name="close")
        base_params = TsmomParams(lookback=30, vol_window=20, bars_per_year=8760)
        ewma_params = TsmomParams(
            lookback=30, vol_window=20, bars_per_year=8760,
            vol_estimator="ewma", ewma_lam=0.94
        )
        sigs_base = tsmom_signals(df, base_params)
        sigs_ewma = tsmom_signals(df, ewma_params)
        # Positions should differ (EWMA reacts differently to vol changes)
        assert not sigs_base["position"].equals(sigs_ewma["position"])
