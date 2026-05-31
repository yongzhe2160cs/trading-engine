"""
Unit tests for analysis/dashboard_analytics.py — the pure number-crunching behind
the dashboard's Signals / Analytics tabs and the CSV export. These build small
synthetic series so they run fast and need no cached data.
"""

import numpy as np
import pandas as pd
import pytest

from strategy.tsmom import TsmomParams
import analysis.dashboard_analytics as da


def _series(values, start="2021-01-01", freq="h"):
    idx = pd.date_range(start, periods=len(values), freq=freq, tz="UTC")
    return pd.Series(values, index=idx)


def _ohlcv(close, start="2021-01-01"):
    idx = pd.date_range(start, periods=len(close), freq="h", tz="UTC")
    c = pd.Series(close, index=idx, dtype=float)
    return pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "volume": 1.0}, index=idx)


def _synthetic_data(n=900, seed=0):
    """Two correlated-ish random-walk assets with a DatetimeIndex — enough bars
    for a small-lookback TSMOM to produce real positions."""
    rng = np.random.default_rng(seed)
    out = {}
    for i, sym in enumerate(("AAA_USDT_USDT", "BBB_USDT_USDT")):
        steps = rng.normal(0.0003 * (i + 1), 0.01, n)
        close = 100 * np.exp(np.cumsum(steps))
        out[sym] = _ohlcv(close)
    return out


SMALL = TsmomParams(
    lookback=48,
    vol_window=48,
    target_vol=0.20,
    max_leverage=1.0,
    rebalance=24,
    bars_per_year=24 * 365,
)


# ── drawdown_periods ────────────────────────────────────────────────────────────


def test_drawdown_periods_identifies_peak_trough_recovery():
    # Up to 120, down to 90 (−25%), back up above 120, then a small dip.
    eq = _series([100, 110, 120, 110, 100, 90, 100, 115, 125, 124])
    periods = da.drawdown_periods(eq, min_depth=0.0)
    assert len(periods) >= 1
    deepest = periods[0]
    assert deepest["depth"] == pytest.approx(-0.25, abs=1e-9)  # (90-120)/120
    assert deepest["start"].startswith("2021-01-01 02")  # the 120 peak bar
    assert deepest["trough"].startswith("2021-01-01 05")  # the 90 trough bar
    assert deepest["recovery"] is not None
    assert deepest["ongoing"] is False
    # days_to_trough is rounded to 2 decimals in the API output, so tolerate that
    # granularity (3/24 = 0.125 d ≈ 3 h).
    assert deepest["days_to_trough"] == pytest.approx(3 / 24, abs=0.01)


def test_drawdown_periods_flags_ongoing_and_sorts_deepest_first():
    # Recovers from a shallow dip, then ends underwater (never recovers).
    eq = _series([100, 95, 100, 130, 120, 110, 105])
    periods = da.drawdown_periods(eq, min_depth=0.0)
    # Deepest is the final, ongoing one: 130 -> 105 = −19.2%.
    assert periods[0]["ongoing"] is True
    assert periods[0]["recovery"] is None
    assert periods[0]["duration_days"] is None
    # Sorted deepest (most negative) first.
    depths = [p["depth"] for p in periods]
    assert depths == sorted(depths)


def test_drawdown_periods_min_depth_filters_noise():
    eq = _series([100, 99.9, 100.1, 99.95, 100.2])  # all dips < 0.5%
    assert da.drawdown_periods(eq, min_depth=0.01) == []


# ── benchmark_stats ─────────────────────────────────────────────────────────────


def test_benchmark_stats_identical_series_beta_one_alpha_zero():
    rng = np.random.default_rng(1)
    r = _series(rng.normal(0, 0.01, 500))
    s = da.benchmark_stats(r, r)
    assert s["beta"] == pytest.approx(1.0, abs=1e-6)
    assert s["alpha_ann"] == pytest.approx(0.0, abs=1e-6)
    assert s["correlation"] == pytest.approx(1.0, abs=1e-6)


def test_benchmark_stats_leveraged_series_beta_two():
    rng = np.random.default_rng(2)
    b = _series(rng.normal(0, 0.01, 500))
    s = da.benchmark_stats(2 * b, b)
    assert s["beta"] == pytest.approx(2.0, abs=1e-6)
    assert s["correlation"] == pytest.approx(1.0, abs=1e-6)


def test_benchmark_stats_needs_two_observations():
    one = _series([0.01])
    assert "error" in da.benchmark_stats(one, one)


# ── efficiency ratio / regime ───────────────────────────────────────────────────


def test_efficiency_ratio_trend_vs_chop():
    trend = _series(np.linspace(100, 200, 200))  # clean monotonic trend
    chop = _series(100 + 5 * np.sin(np.arange(200)))  # oscillating, round-trips
    er_trend = da.efficiency_ratio(trend, window=48).iloc[-1]
    er_chop = da.efficiency_ratio(chop, window=48).iloc[-1]
    assert er_trend == pytest.approx(1.0, abs=1e-9)
    assert er_chop < 0.2


# ── attribution ─────────────────────────────────────────────────────────────────


def test_attribution_buckets_present_and_shares_sum_to_one():
    data = _synthetic_data()
    res = da.attribution(data, SMALL)
    assert set(res) >= {
        "by_asset",
        "by_direction",
        "by_year",
        "by_regime",
        "total_return_additive",
        "total_return_compound",
    }
    # Each breakdown's shares sum to 1 (additive decomposition of the same total).
    for key in ("by_asset", "by_direction", "by_year", "by_regime"):
        shares = sum(r["pct_of_total"] for r in res[key])
        assert shares == pytest.approx(1.0, abs=1e-3), f"{key} shares={shares}"
    # by_asset has exactly the two synthetic assets.
    assert {r["bucket"] for r in res["by_asset"]} == set(data)
    # Direction buckets are a subset of the expected labels.
    assert {r["bucket"] for r in res["by_direction"]} <= {"long", "short"}


def test_attribution_by_asset_contributions_sum_to_additive_total():
    data = _synthetic_data(seed=3)
    res = da.attribution(data, SMALL)
    asset_sum = sum(r["contribution"] for r in res["by_asset"])
    assert asset_sum == pytest.approx(res["total_return_additive"], abs=1e-6)


# ── trade ledger ────────────────────────────────────────────────────────────────


def test_trade_ledger_rows_have_required_fields_and_signed_returns():
    data = _synthetic_data(seed=4)
    led = da.trade_ledger(data, SMALL)
    assert led, "expected at least one round-trip trade"
    cols = {
        "symbol",
        "side",
        "entry_time",
        "exit_time",
        "entry_price",
        "exit_price",
        "bars_held",
        "avg_target",
        "return_pct",
    }
    for row in led:
        assert cols <= set(row)
        assert row["side"] in ("LONG", "SHORT")
        assert row["bars_held"] >= 0
        # A long's return has the same sign as the price move; a short's is opposite.
        move = row["exit_price"] / row["entry_price"] - 1.0
        if row["side"] == "LONG" and abs(move) > 1e-9:
            assert np.sign(row["return_pct"]) == np.sign(move)
        elif row["side"] == "SHORT" and abs(move) > 1e-9:
            assert np.sign(row["return_pct"]) == -np.sign(move)
    # Ledger is sorted by entry time.
    times = [r["entry_time"] for r in led]
    assert times == sorted(times)


def test_signal_strengths_shape_and_bounds():
    data = _synthetic_data(seed=5)
    rows = da.signal_strengths(data, SMALL)
    assert len(rows) == 2
    for r in rows:
        assert r["side"] in ("LONG", "SHORT", "FLAT")
        assert 0.0 <= r["strength"] <= 100.0
        # strength is |position| as a % of the leverage cap, rounded to 1 decimal
        # in the API output — tolerate that rounding granularity.
        assert r["strength"] == pytest.approx(
            min(abs(r["position"]) / SMALL.max_leverage, 1) * 100, abs=0.05
        )
