"""Unit tests for the pure helper functions in backtest/engine.py.

These small functions encode real correctness rules — liquidation pricing,
ADX size scaling, the causal percentile rank, funding-bar detection, the
risk-overlay columns and the drawdown metric. They are exercised indirectly by
the full-engine tests, but the edge branches (degenerate leverage, the
NaN/too-little-data rank, the non-datetime VaR proxy, the empty curve) deserve
direct, deterministic coverage so a regression points straight at the rule that
broke.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backtest.engine import (
    RealismParams,
    _add_risk_overlays,
    _adx_scale,
    _impact_fraction,
    _is_funding_bar,
    _liquidation_price,
    _max_drawdown,
    _pct_rank_last,
)
from config.settings import RiskParams


# ── _liquidation_price ───────────────────────────────────────────────────────


class TestLiquidationPrice:
    def test_long_formula(self):
        # entry * (1 - 1/lev + mmr)
        liq = _liquidation_price("long", 100.0, leverage=10.0, maint_margin_rate=0.005)
        assert liq == pytest.approx(100.0 * (1 - 0.1 + 0.005))

    def test_short_formula(self):
        liq = _liquidation_price("short", 100.0, leverage=10.0, maint_margin_rate=0.005)
        assert liq == pytest.approx(100.0 * (1 + 0.1 - 0.005))

    def test_zero_leverage_long_floors_at_zero(self):
        # No leverage → a long can never be liquidated by price (floor 0.0).
        assert _liquidation_price("long", 100.0, leverage=0.0, maint_margin_rate=0.005) == 0.0

    def test_zero_leverage_short_is_infinite(self):
        # …and a short's liquidation is unreachable (+inf).
        assert _liquidation_price("short", 100.0, leverage=0.0, maint_margin_rate=0.005) == float(
            "inf"
        )


# ── _impact_fraction ─────────────────────────────────────────────────────────


class TestImpactFraction:
    def test_disabled_returns_zero(self):
        rp = RealismParams(market_impact=False)
        assert _impact_fraction(10.0, 1000.0, rp) == 0.0

    def test_nonpositive_size_returns_zero(self):
        rp = RealismParams(market_impact=True)
        assert _impact_fraction(0.0, 1000.0, rp) == 0.0

    def test_zero_volume_is_full_participation(self):
        # A zero-volume bar is treated as 100% participation (worst case).
        rp = RealismParams(market_impact=True, impact_coef=0.02, impact_exponent=1.0)
        assert _impact_fraction(5.0, 0.0, rp) == pytest.approx(0.02)


# ── _adx_scale ───────────────────────────────────────────────────────────────


class TestAdxScale:
    def test_none_value_is_neutral(self):
        rp = RiskParams(adx_size_scale=True, adx_threshold_ref=25.0)
        assert _adx_scale(rp, None) == 1.0

    def test_disabled_is_neutral(self):
        rp = RiskParams(adx_size_scale=False, adx_threshold_ref=25.0)
        assert _adx_scale(rp, 100.0) == 1.0

    def test_below_reference_is_neutral(self):
        rp = RiskParams(adx_size_scale=True, adx_threshold_ref=25.0)
        assert _adx_scale(rp, 20.0) == 1.0

    def test_proportional_above_reference(self):
        rp = RiskParams(adx_size_scale=True, adx_threshold_ref=25.0, adx_size_scale_max=1.5)
        assert _adx_scale(rp, 30.0) == pytest.approx(30.0 / 25.0)

    def test_capped_at_max(self):
        rp = RiskParams(adx_size_scale=True, adx_threshold_ref=25.0, adx_size_scale_max=1.5)
        assert _adx_scale(rp, 100.0) == pytest.approx(1.5)


# ── _is_funding_bar ──────────────────────────────────────────────────────────


class TestIsFundingBar:
    HOURS = {0, 8, 16}

    def test_true_on_funding_hour_top_of_hour(self):
        assert _is_funding_bar(pd.Timestamp("2025-01-01 08:00", tz="UTC"), self.HOURS)

    def test_false_off_funding_hour(self):
        assert not _is_funding_bar(pd.Timestamp("2025-01-01 09:00", tz="UTC"), self.HOURS)

    def test_false_subhourly_within_funding_hour(self):
        # 08:15 must NOT be charged — only minute == 0 settles funding.
        assert not _is_funding_bar(pd.Timestamp("2025-01-01 08:15", tz="UTC"), self.HOURS)


# ── _pct_rank_last (causal percentile) ───────────────────────────────────────


class TestPctRankLast:
    def test_max_value_ranks_one(self):
        assert _pct_rank_last(np.array([1.0, 2.0, 3.0])) == pytest.approx(1.0)

    def test_min_value_ranks_low(self):
        # current is the smallest → only itself is ≤ current → 1/3.
        assert _pct_rank_last(np.array([3.0, 2.0, 1.0])) == pytest.approx(1.0 / 3.0)

    def test_nan_current_returns_nan(self):
        assert np.isnan(_pct_rank_last(np.array([1.0, 2.0, np.nan])))

    def test_too_little_data_returns_nan(self):
        assert np.isnan(_pct_rank_last(np.array([np.nan, 5.0])))  # only 1 valid obs

    def test_ignores_nans_in_window(self):
        # 3 valid obs, current (3.0) is the max → 3/3.
        assert _pct_rank_last(np.array([1.0, np.nan, 2.0, 3.0])) == pytest.approx(1.0)


# ── _add_risk_overlays ───────────────────────────────────────────────────────


class TestAddRiskOverlays:
    def _frame(self, index):
        rng = np.random.default_rng(0)
        close = 100.0 * np.cumprod(1.0 + rng.normal(0, 0.01, len(index)))
        return pd.DataFrame({"close": close}, index=index)

    def test_datetime_index_path(self):
        idx = pd.date_range("2025-01-01", periods=400, freq="1h", tz="UTC")
        out = _add_risk_overlays(self._frame(idx), RiskParams())
        assert {"rvol_rank", "var1d"} <= set(out.columns)
        # Neutral fills mean no rows are ever dropped and nothing is NaN.
        assert len(out) == len(idx)
        assert out["rvol_rank"].notna().all()
        assert out["var1d"].notna().all()
        assert ((out["rvol_rank"] >= 0.0) & (out["rvol_rank"] <= 1.0)).all()

    def test_non_datetime_index_uses_24bar_proxy(self):
        # A non-DatetimeIndex takes the 24-bar "day" proxy branch.
        idx = pd.RangeIndex(400)
        out = _add_risk_overlays(self._frame(idx), RiskParams())
        assert {"rvol_rank", "var1d"} <= set(out.columns)
        assert out["var1d"].notna().all()  # filled, never NaN

    def test_does_not_mutate_input(self):
        idx = pd.RangeIndex(100)
        df = self._frame(idx)
        cols_before = set(df.columns)
        _add_risk_overlays(df, RiskParams())
        assert set(df.columns) == cols_before  # operated on a copy


# ── _max_drawdown ────────────────────────────────────────────────────────────


class TestMaxDrawdown:
    def test_empty_curve_is_zero(self):
        assert _max_drawdown(pd.Series(dtype=float)) == 0.0

    def test_monotonic_up_has_no_drawdown(self):
        assert _max_drawdown(pd.Series([1.0, 2.0, 3.0, 4.0])) == pytest.approx(0.0)

    def test_peak_to_trough_fraction(self):
        # Peak 100 → trough 60 → -40%.
        assert _max_drawdown(pd.Series([100.0, 80.0, 60.0, 90.0])) == pytest.approx(-0.4)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
