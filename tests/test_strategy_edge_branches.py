"""Edge-branch coverage for refuted-strategy helper functions: the cadence
inference fallbacks (funding_arb / stat_arb) and the unknown-method guard in the
multi-timeframe direction combiner."""

from __future__ import annotations

import pandas as pd
import pytest

from strategy.funding_arb import INTERVALS_PER_YEAR, infer_intervals_per_year
from strategy.multi_tf_tsmom import combine_directions
from strategy.stat_arb import _infer_bars_per_year

# ── funding_arb.infer_intervals_per_year ─────────────────────────────────────


def test_infer_intervals_non_datetime_or_short_returns_fallback():
    assert infer_intervals_per_year([1, 2, 3]) == INTERVALS_PER_YEAR  # not a DatetimeIndex
    assert infer_intervals_per_year(pd.DatetimeIndex(["2024-01-01"])) == INTERVALS_PER_YEAR  # <2


def test_infer_intervals_zero_spacing_returns_fallback():
    dup = pd.DatetimeIndex(["2024-01-01 00:00"] * 3)  # median spacing 0 → fallback
    assert infer_intervals_per_year(dup, fallback=999) == 999


def test_infer_intervals_8h_cadence():
    idx = pd.date_range("2024-01-01", periods=100, freq="8h")
    assert infer_intervals_per_year(idx) == round(24.0 / 8 * 365)  # 1095


# ── multi_tf_tsmom.combine_directions ────────────────────────────────────────


def test_combine_directions_unknown_method_raises():
    idx = pd.date_range("2024-01-01", periods=5, freq="1h")
    D = pd.DataFrame({"a": [1.0] * 5, "b": [1.0] * 5}, index=idx)
    V = pd.DataFrame({"a": [0.1] * 5, "b": [0.1] * 5}, index=idx)
    with pytest.raises(ValueError, match="unknown combination method"):
        combine_directions(D, V, method="bogus")


# ── stat_arb._infer_bars_per_year ────────────────────────────────────────────


def test_infer_bars_non_datetime_returns_fallback():
    assert _infer_bars_per_year([1, 2, 3], fallback=42) == 42


def test_infer_bars_1h_cadence():
    idx = pd.date_range("2024-01-01", periods=50, freq="1h")
    assert _infer_bars_per_year(idx) == 24 * 365


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
