"""Tests for the optional validation hook in data.csv_loader.

Covers load_ohlcv_csv(validate=...) and its on_error modes, plus the
load_multiple_csv passthrough. Deterministic, offline.
"""

from __future__ import annotations

import warnings

import pandas as pd
import pytest

from data import csv_loader
from data.csv_loader import DataQualityError

from tests._ohlcv_fixtures import make_ohlcv


def _epoch_ms(index):
    return (index - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta("1ms")


def _write_csv(path, df):
    out = df.copy()
    out.insert(0, "timestamp", _epoch_ms(out.index))
    out.to_csv(path, index=False)
    return path


def _write_symbol(cache_dir, symbol, df, timeframe="1h"):
    return _write_csv(cache_dir / f"{symbol}_{timeframe}.csv", df)


# --- happy path ----------------------------------------------------------
def test_validate_clean_frame_passes(tmp_path):
    path = _write_symbol(tmp_path, "BTC_USDT_USDT", make_ohlcv(n=200))
    df = csv_loader.load_ohlcv_csv(path, validate=True)
    assert len(df) == 200
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]


def test_validate_default_off(tmp_path):
    # A frame with a continuity gap loads fine when validation is off.
    g = make_ohlcv(n=50)
    g = g.drop(g.index[10:13])  # 3-bar hole
    path = _write_symbol(tmp_path, "BTC_USDT_USDT", g)
    df = csv_loader.load_ohlcv_csv(path)  # validate defaults to False
    assert len(df) == 47


# --- on_error='raise' ----------------------------------------------------
def test_validate_raises_on_bad_ohlc(tmp_path):
    df = make_ohlcv(n=40)
    # Break OHLC ordering: high below close (survives the loader's cleaning,
    # which only drops NaN / dedupes / sorts).
    row = 5
    df.iloc[row, df.columns.get_loc("high")] = df.iloc[row]["close"] - 1.0
    path = _write_symbol(tmp_path, "BTC_USDT_USDT", df)
    with pytest.raises(DataQualityError) as exc:
        csv_loader.load_ohlcv_csv(path, validate=True)
    assert exc.value.report is not None
    assert any(i.code == "high_not_max" for i in exc.value.report.errors)


def test_validate_raises_on_negative_volume(tmp_path):
    df = make_ohlcv(n=40)
    df.iloc[3, df.columns.get_loc("volume")] = -5.0
    path = _write_symbol(tmp_path, "BTC_USDT_USDT", df)
    with pytest.raises(DataQualityError):
        csv_loader.load_ohlcv_csv(path, validate=True)


# --- on_error='warn' -----------------------------------------------------
def test_validate_warn_on_error_returns_frame(tmp_path):
    df = make_ohlcv(n=40)
    df.iloc[5, df.columns.get_loc("high")] = df.iloc[5]["close"] - 1.0
    path = _write_symbol(tmp_path, "BTC_USDT_USDT", df)
    with pytest.warns(UserWarning, match="failed data-quality validation"):
        out = csv_loader.load_ohlcv_csv(path, validate=True, on_error="warn")
    assert len(out) == 40


def test_validate_warn_on_continuity_gap(tmp_path):
    g = make_ohlcv(n=50)
    g = g.drop(g.index[10:13])
    path = _write_symbol(tmp_path, "BTC_USDT_USDT", g)
    with pytest.warns(UserWarning, match="data-quality warnings"):
        out = csv_loader.load_ohlcv_csv(path, validate=True, on_error="warn")
    assert len(out) == 47


def test_validate_warn_clean_frame_no_warning(tmp_path):
    path = _write_symbol(tmp_path, "BTC_USDT_USDT", make_ohlcv(n=100))
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # any warning becomes an exception
        out = csv_loader.load_ohlcv_csv(path, validate=True, on_error="warn")
    assert len(out) == 100


# --- on_error='ignore' ---------------------------------------------------
def test_validate_ignore_returns_frame_silently(tmp_path):
    df = make_ohlcv(n=40)
    df.iloc[5, df.columns.get_loc("high")] = df.iloc[5]["close"] - 1.0
    path = _write_symbol(tmp_path, "BTC_USDT_USDT", df)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = csv_loader.load_ohlcv_csv(path, validate=True, on_error="ignore")
    assert len(out) == 40


def test_invalid_on_error_rejected(tmp_path):
    path = _write_symbol(tmp_path, "BTC_USDT_USDT", make_ohlcv(n=20))
    with pytest.raises(ValueError, match="on_error must be"):
        csv_loader.load_ohlcv_csv(path, validate=True, on_error="explode")


# --- load_multiple_csv passthrough --------------------------------------
def test_load_multiple_validate_passthrough_raises(tmp_path):
    good = make_ohlcv(n=40, seed=1)
    bad = make_ohlcv(n=40, seed=2)
    bad.iloc[5, bad.columns.get_loc("high")] = bad.iloc[5]["close"] - 1.0
    _write_symbol(tmp_path, "BTC_USDT_USDT", good)
    _write_symbol(tmp_path, "ETH_USDT_USDT", bad)
    with pytest.raises(DataQualityError):
        csv_loader.load_multiple_csv(tmp_path, ["BTC_USDT_USDT", "ETH_USDT_USDT"], validate=True)


def test_load_multiple_validate_clean(tmp_path):
    _write_symbol(tmp_path, "BTC_USDT_USDT", make_ohlcv(n=40, seed=1))
    _write_symbol(tmp_path, "ETH_USDT_USDT", make_ohlcv(n=40, seed=2))
    out = csv_loader.load_multiple_csv(tmp_path, ["BTC_USDT_USDT", "ETH_USDT_USDT"], validate=True)
    assert set(out) == {"BTC_USDT_USDT", "ETH_USDT_USDT"}
    assert all(len(v) == 40 for v in out.values())
