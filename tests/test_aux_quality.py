"""Tests for data.aux_quality — validation of non-OHLCV cached series.

Uses tiny inline frames (no dependency on the gitignored real cache).
"""

from __future__ import annotations

import pandas as pd

from data import aux_quality


def _ts_ms(start="2022-01-01", periods=10, freq="8h"):
    idx = pd.date_range(start, periods=periods, freq=freq, tz="UTC")
    return (idx - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta("1ms")


def _funding_df(periods=10, freq="8h"):
    return pd.DataFrame(
        {
            "timestamp": _ts_ms(periods=periods, freq=freq),
            "funding_rate": [0.0001 * (i % 3 - 1) for i in range(periods)],
        }
    )


# --- happy path ----------------------------------------------------------
def test_clean_funding_passes():
    r = aux_quality.validate_aux_frame(
        _funding_df(),
        name="BTC_USDT_funding_full.csv",
        value_columns=["funding_rate"],
        expected_freq="8h",
    )
    assert r.ok
    assert r.rows == 10
    assert r.start is not None and r.end is not None


def test_report_to_dict():
    d = aux_quality.validate_aux_frame(_funding_df(), name="f.csv").to_dict()
    assert d["ok"] is True
    assert set(d) >= {"name", "rows", "columns", "start", "end", "ok", "issues"}


def test_default_value_columns_are_all_non_timestamp():
    df = pd.DataFrame({"timestamp": _ts_ms(periods=5), "a": [1, 2, 3, 4, 5], "b": [1.0] * 5})
    r = aux_quality.validate_aux_frame(df)
    assert r.ok
    assert "a" in r.columns and "b" in r.columns


# --- timestamp errors ----------------------------------------------------
def test_no_timestamp_column():
    df = pd.DataFrame({"funding_rate": [0.1, 0.2]})
    r = aux_quality.validate_aux_frame(df)
    assert not r.ok
    assert any(i.code == "no_timestamp" for i in r.errors)


def test_unsorted_timestamps():
    df = _funding_df()
    df = df.iloc[::-1].reset_index(drop=True)
    r = aux_quality.validate_aux_frame(df, value_columns=["funding_rate"])
    assert any(i.code == "timestamp_unsorted" for i in r.errors)


def test_duplicate_timestamps():
    df = _funding_df(periods=5)
    df = pd.concat([df, df.iloc[[2]]], ignore_index=True).sort_values("timestamp")
    r = aux_quality.validate_aux_frame(df, value_columns=["funding_rate"])
    assert any(i.code == "timestamp_duplicate" for i in r.errors)


def test_iso_string_timestamps_parse():
    df = pd.DataFrame(
        {
            "timestamp": ["2022-01-01T00:00:00Z", "2022-01-01T08:00:00Z"],
            "funding_rate": [0.0, 0.0001],
        }
    )
    r = aux_quality.validate_aux_frame(df, value_columns=["funding_rate"])
    assert r.ok
    assert r.start == pd.Timestamp("2022-01-01T00:00:00Z")


# --- value errors --------------------------------------------------------
def test_missing_value_column():
    df = _funding_df()
    r = aux_quality.validate_aux_frame(df, value_columns=["mvrv"])
    assert any(i.code == "missing_columns" for i in r.errors)


def test_nan_value_is_error():
    df = _funding_df()
    df.loc[3, "funding_rate"] = float("nan")
    r = aux_quality.validate_aux_frame(df, value_columns=["funding_rate"])
    assert any(i.code == "nan_values" for i in r.errors)


def test_non_numeric_value_is_error():
    df = _funding_df()
    df["funding_rate"] = df["funding_rate"].astype(str)
    r = aux_quality.validate_aux_frame(df, value_columns=["funding_rate"])
    assert any(i.code == "non_numeric" for i in r.errors)


def test_out_of_bounds_error():
    df = _funding_df()
    df.loc[2, "funding_rate"] = 0.5  # absurd 50% funding
    r = aux_quality.validate_aux_frame(
        df, value_columns=["funding_rate"], bounds={"funding_rate": (-0.05, 0.05)}
    )
    assert any(i.code == "out_of_bounds" for i in r.errors)


def test_bounds_one_sided():
    df = pd.DataFrame({"timestamp": _ts_ms(periods=4), "mvrv": [1.0, -0.5, 2.0, 3.0]})
    r = aux_quality.validate_aux_frame(df, value_columns=["mvrv"], bounds={"mvrv": (0.0, None)})
    assert any(i.code == "out_of_bounds" for i in r.errors)


# --- continuity ----------------------------------------------------------
def test_gap_detection_warning():
    df = _funding_df(periods=10, freq="8h")
    df = df.drop([4, 5]).reset_index(drop=True)  # remove two 8h bars
    r = aux_quality.validate_aux_frame(df, value_columns=["funding_rate"], expected_freq="8h")
    assert r.ok  # gaps are warnings
    assert any(i.code == "missing_bars" for i in r.warnings)
    miss = next(i for i in r.warnings if i.code == "missing_bars")
    assert miss.count == 2


def test_no_freq_skips_gap_check():
    df = _funding_df(periods=10)
    df = df.drop([4, 5]).reset_index(drop=True)
    r = aux_quality.validate_aux_frame(df, value_columns=["funding_rate"])
    assert not any(i.code == "missing_bars" for i in r.warnings)


# --- CLI -----------------------------------------------------------------
def test_cli_validates_written_files(tmp_path, capsys):
    _funding_df().to_csv(tmp_path / "BTC_USDT_funding_full.csv", index=False)
    onchain = pd.DataFrame(
        {"timestamp": _ts_ms(periods=5, freq="1D"), "mvrv": [1.0, 1.2, 1.1, 1.3, 1.25]}
    )
    onchain.to_csv(tmp_path / "btc_onchain.csv", index=False)
    rc = aux_quality.main(["--cache-dir", str(tmp_path)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "BTC_USDT_funding_full.csv" in out
    assert "btc_onchain.csv" in out


def test_cli_strict_flags_errors(tmp_path):
    bad = _funding_df()
    bad.loc[1, "funding_rate"] = 9.0  # way out of bounds
    bad.to_csv(tmp_path / "BTC_USDT_funding_full.csv", index=False)
    rc = aux_quality.main(["--cache-dir", str(tmp_path), "--strict"])
    assert rc == 1


def test_cli_no_files(tmp_path, capsys):
    rc = aux_quality.main(["--cache-dir", str(tmp_path)])
    assert rc == 0
    assert "No known auxiliary" in capsys.readouterr().err


def test_cli_glob_picks_up_multiple_symbols(tmp_path, capsys):
    _funding_df().to_csv(tmp_path / "BTC_USDT_funding_full.csv", index=False)
    _funding_df().to_csv(tmp_path / "ETH_USDT_funding_full.csv", index=False)
    rc = aux_quality.main(["--cache-dir", str(tmp_path)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "BTC_USDT_funding_full.csv" in out
    assert "ETH_USDT_funding_full.csv" in out


def test_bad_timestamp_values_error():
    df = pd.DataFrame({"timestamp": ["not-a-date", "also-bad"], "funding_rate": [0.0, 0.1]})
    r = aux_quality.validate_aux_frame(df, value_columns=["funding_rate"])
    # Either unparseable (bad_timestamp) or all-NaT (timestamp_nan) — both errors.
    assert not r.ok
