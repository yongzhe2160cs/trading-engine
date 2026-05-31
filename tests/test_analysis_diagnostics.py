"""Tests for the previously-untested analysis diagnostic modules' pure logic:
the signal funnel, the per-year buy&hold helper, and the metric parser.

These are research/diagnostic scripts; we pin their deterministic pure cores
(the parts that don't drive a full backtest) so a regression in the diagnostics
is caught. The backtest-driving entry points (breakdown / run_sensitivity) are
exercised indirectly by the engine suite.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from analysis.regime_breakdown import _buyhold_pct
from analysis.sensitivity import _parse_metric
from analysis.signal_funnel import funnel
from config.settings import StrategyParams
from data.synthetic import make_gbm_series

# ── signal_funnel.funnel ─────────────────────────────────────────────────────


def test_funnel_table_shape_and_monotonic_survival():
    raw = make_gbm_series(days=120, seed=5)
    out, n_cross_up, n_cross_down = funnel(raw, StrategyParams(adx_filter=False))

    assert set(out.columns) == {"side", "condition", "indep_pass", "cumulative"}
    assert isinstance(n_cross_up, int) and isinstance(n_cross_down, int)

    for side in ("LONG", "SHORT"):
        sub = out[out["side"] == side]
        assert not sub.empty
        cum = sub["cumulative"].tolist()
        # Cumulative survival can only shrink as conditions are ANDed on.
        assert cum == sorted(cum, reverse=True)
        # Each cumulative count is bounded by that row's independent pass count.
        assert (sub["cumulative"] <= sub["indep_pass"]).all()
        assert (sub["cumulative"] >= 0).all()


def test_funnel_adx_filter_row_present_when_enabled():
    raw = make_gbm_series(days=120, seed=6)
    out, _, _ = funnel(raw, StrategyParams(adx_filter=True, adx_threshold=20))
    assert (out["condition"] == "adx>thr").any()


# ── regime_breakdown._buyhold_pct ────────────────────────────────────────────


def _year_df(year, start, end, n=10):
    idx = pd.date_range(f"{year}-01-01", periods=n, freq="D", tz="UTC")
    return pd.DataFrame({"close": np.linspace(start, end, n)}, index=idx)


def test_buyhold_pct_computes_return_for_year():
    df = _year_df(2024, 100.0, 110.0)
    assert _buyhold_pct(df, 2024) == pytest.approx(10.0)  # +10%


def test_buyhold_pct_negative_for_decline():
    df = _year_df(2024, 100.0, 80.0)
    assert _buyhold_pct(df, 2024) == pytest.approx(-20.0)


def test_buyhold_pct_nan_when_year_absent():
    df = _year_df(2024, 100.0, 110.0)
    assert math.isnan(_buyhold_pct(df, 2025))  # no 2025 bars → <2 → NaN


# ── sensitivity._parse_metric ────────────────────────────────────────────────


def test_parse_metric_strips_percent():
    assert _parse_metric({"total_return": "12.5%"}, "total_return") == pytest.approx(12.5)


def test_parse_metric_handles_negative():
    assert _parse_metric({"max_drawdown": "-3.2%"}, "max_drawdown") == pytest.approx(-3.2)


def test_parse_metric_missing_key_defaults_zero():
    assert _parse_metric({}, "sharpe_daily") == 0.0


def test_parse_metric_unparseable_returns_zero():
    assert _parse_metric({"x": "n/a"}, "x") == 0.0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
