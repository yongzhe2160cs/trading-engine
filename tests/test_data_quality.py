"""Tests for data.quality — the OHLCV validation gate."""

from __future__ import annotations

import pandas as pd
import pytest

from data import quality

from tests._ohlcv_fixtures import make_ohlcv


def test_clean_frame_passes():
    df = make_ohlcv(n=500)
    report = quality.validate_ohlcv(df, interval="1h", symbol="SYNTH")
    assert report.ok
    assert report.errors == []
    assert report.rows == 500
    assert report.symbol == "SYNTH"
    assert report.missing_bars == 0


def test_report_to_dict_roundtrips_keys():
    df = make_ohlcv(n=50)
    d = quality.validate_ohlcv(df).to_dict()
    assert d["ok"] is True
    assert d["rows"] == 50
    assert set(d) >= {
        "symbol",
        "interval",
        "rows",
        "start",
        "end",
        "ok",
        "issues",
        "gaps",
    }


def test_missing_column_is_error():
    df = make_ohlcv(n=20).drop(columns=["volume"])
    report = quality.validate_ohlcv(df)
    assert not report.ok
    codes = {i.code for i in report.errors}
    assert "missing_columns" in codes


def test_non_datetime_index_short_circuits():
    df = make_ohlcv(n=20).reset_index(drop=True)
    report = quality.validate_ohlcv(df)
    assert not report.ok
    assert any(i.code == "index_not_datetime" for i in report.errors)
    # continuity checks skipped, so no gaps computed
    assert report.gaps == []


def test_tz_naive_index_is_error():
    df = make_ohlcv(n=20)
    df.index = df.index.tz_localize(None)
    report = quality.validate_ohlcv(df)
    assert any(i.code == "index_not_tz_aware" for i in report.errors)


def test_unsorted_index_is_error():
    df = make_ohlcv(n=20)
    df = df.iloc[::-1]  # descending
    report = quality.validate_ohlcv(df)
    assert any(i.code == "index_unsorted" for i in report.errors)


def test_duplicate_timestamps_is_error():
    df = make_ohlcv(n=20)
    df = pd.concat([df, df.iloc[[5]]]).sort_index()
    report = quality.validate_ohlcv(df)
    assert any(i.code == "duplicate_timestamps" for i in report.errors)
    # duplicate index suppresses gap detection (ambiguous spacing)
    assert report.gaps == []


def test_nan_value_is_error():
    df = make_ohlcv(n=20)
    df.iloc[3, df.columns.get_loc("close")] = float("nan")
    report = quality.validate_ohlcv(df)
    assert any(i.code == "nan_values" for i in report.errors)


def test_non_positive_price_is_error():
    df = make_ohlcv(n=20)
    df.iloc[2, df.columns.get_loc("low")] = -5.0
    report = quality.validate_ohlcv(df)
    codes = {i.code for i in report.errors}
    assert "non_positive_price" in codes


def test_high_not_max_is_error():
    df = make_ohlcv(n=20)
    # Force high below the close so it can't be the bar max.
    row = 4
    df.iloc[row, df.columns.get_loc("high")] = df.iloc[row]["close"] - 1.0
    report = quality.validate_ohlcv(df)
    assert any(i.code == "high_not_max" for i in report.errors)


def test_low_not_min_is_error():
    df = make_ohlcv(n=20)
    row = 6
    df.iloc[row, df.columns.get_loc("low")] = df.iloc[row]["close"] + 1.0
    report = quality.validate_ohlcv(df)
    assert any(i.code == "low_not_min" for i in report.errors)


def test_negative_volume_is_error_zero_is_warning():
    df = make_ohlcv(n=20)
    df.iloc[1, df.columns.get_loc("volume")] = -1.0
    df.iloc[2, df.columns.get_loc("volume")] = 0.0
    report = quality.validate_ohlcv(df)
    assert any(i.code == "negative_volume" for i in report.errors)
    assert any(i.code == "zero_volume" for i in report.warnings)


def test_non_numeric_column_is_error():
    df = make_ohlcv(n=20)
    df["close"] = df["close"].astype(str)
    report = quality.validate_ohlcv(df)
    assert any(i.code == "non_numeric_columns" for i in report.errors)


def test_missing_bars_warning_and_gap_accounting():
    df = make_ohlcv(n=30)
    # Drop 3 consecutive bars to create a single 4h gap (3 missing).
    df = df.drop(df.index[10:13])
    report = quality.validate_ohlcv(df, interval="1h")
    assert report.ok  # gaps are warnings, not errors
    assert any(i.code == "missing_bars" for i in report.warnings)
    assert report.missing_bars == 3
    assert len(report.gaps) == 1
    assert report.gaps[0].missing == 3


def test_price_jump_warning():
    df = make_ohlcv(n=20)
    # 50% jump on bar 7 — but keep OHLC ordering valid.
    loc = 7
    new_close = df.iloc[loc - 1]["close"] * 1.5
    df.iloc[loc, df.columns.get_loc("close")] = new_close
    df.iloc[loc, df.columns.get_loc("high")] = new_close + 1
    df.iloc[loc, df.columns.get_loc("open")] = df.iloc[loc - 1]["close"]
    df.iloc[loc, df.columns.get_loc("low")] = df.iloc[loc - 1]["close"] - 1
    report = quality.validate_ohlcv(df, interval="1h", jump_threshold=0.20)
    assert any(i.code == "price_jumps" for i in report.warnings)


def test_jump_threshold_none_disables_jump_check():
    df = make_ohlcv(n=20)
    loc = 7
    df.iloc[loc, df.columns.get_loc("close")] = df.iloc[loc - 1]["close"] * 2
    df.iloc[loc, df.columns.get_loc("high")] = df.iloc[loc]["close"] + 1
    report = quality.validate_ohlcv(df, jump_threshold=None)
    assert not any(i.code == "price_jumps" for i in report.issues)


def test_find_gaps_empty_for_short_index():
    idx = pd.DatetimeIndex(["2022-01-01"], tz="UTC")
    assert quality.find_gaps(idx, "1h") == []


def test_interval_to_timedelta_known_and_unknown():
    assert quality.interval_to_timedelta("4h") == pd.Timedelta(hours=4)
    with pytest.raises(ValueError):
        quality.interval_to_timedelta("3y")


def test_cli_runs_over_cache(capsys):
    # Smoke test the CLI against whatever is cached; just assert it returns 0
    # and prints something. Cache may be empty in CI -> still returns 0.
    rc = quality.main(["--interval", "1h"])
    assert rc == 0
    captured = capsys.readouterr()
    combined = captured.out + captured.err
    assert "symbol" in combined or "No cached" in combined
