"""Tests for data.store — parquet conversion, lazy range loading, LRU cache."""

from __future__ import annotations

import pandas as pd
import pytest

from data import store

from tests._ohlcv_fixtures import make_ohlcv


def _epoch_ms(index):
    # Resolution-independent epoch-ms (index .astype("int64") units vary by
    # pandas version / index resolution, which silently corrupts timestamps).
    return (index - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta("1ms")


def _write_csv(cache_dir, symbol, df, interval="1h"):
    out = df.copy()
    out.insert(0, "timestamp", _epoch_ms(out.index))
    path = cache_dir / f"{symbol}_{interval}.csv"
    out.to_csv(path, index=False)
    return path


# --- conversion ----------------------------------------------------------
def test_to_parquet_creates_and_is_noop(tmp_path):
    _write_csv(tmp_path, "BTC_USDT_USDT", make_ohlcv(n=100))
    pq = store.to_parquet("BTC_USDT_USDT", cache_dir=tmp_path)
    assert pq.exists() and pq.suffix == ".parquet"
    mtime = pq.stat().st_mtime_ns
    # Second call is a no-op (does not rewrite).
    again = store.to_parquet("BTC_USDT_USDT", cache_dir=tmp_path)
    assert again == pq
    assert pq.stat().st_mtime_ns == mtime


def test_to_parquet_overwrite(tmp_path):
    _write_csv(tmp_path, "BTC_USDT_USDT", make_ohlcv(n=50))
    pq = store.to_parquet("BTC_USDT_USDT", cache_dir=tmp_path)
    first = pq.read_bytes()
    # Rewrite with different data + overwrite.
    _write_csv(tmp_path, "BTC_USDT_USDT", make_ohlcv(n=80, seed=7))
    store.to_parquet("BTC_USDT_USDT", cache_dir=tmp_path, overwrite=True)
    assert pq.read_bytes() != first
    assert len(store._read_file(pq)) == 80


def test_to_parquet_missing_csv_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        store.to_parquet("NOPE_USDT_USDT", cache_dir=tmp_path)


def test_convert_all(tmp_path):
    _write_csv(tmp_path, "BTC_USDT_USDT", make_ohlcv(n=30))
    _write_csv(tmp_path, "ETH_USDT_USDT", make_ohlcv(n=40))
    paths = store.convert_all(cache_dir=tmp_path)
    assert len(paths) == 2
    assert all(p.suffix == ".parquet" and p.exists() for p in paths)


def test_parquet_matches_csv_roundtrip(tmp_path):
    df = make_ohlcv(n=120)
    _write_csv(tmp_path, "BTC_USDT_USDT", df)
    store.to_parquet("BTC_USDT_USDT", cache_dir=tmp_path)
    from_pq = store._read_file(tmp_path / "BTC_USDT_USDT_1h.parquet")
    from_csv = store._read_file(tmp_path / "BTC_USDT_USDT_1h.csv")
    pd.testing.assert_frame_equal(from_pq, from_csv)


# --- loading -------------------------------------------------------------
def test_load_full_frame(tmp_path):
    _write_csv(tmp_path, "BTC_USDT_USDT", make_ohlcv(n=100))
    s = store.OhlcvStore(tmp_path)
    df = s.load("BTC_USDT_USDT")
    assert len(df) == 100
    assert list(df.columns) == list(store.OHLCV_COLUMNS)
    assert df.index.tz is not None


def test_load_range_csv_path(tmp_path):
    full = make_ohlcv(n=100)
    _write_csv(tmp_path, "BTC_USDT_USDT", full)
    s = store.OhlcvStore(tmp_path, prefer_parquet=False)
    start = full.index[20]
    end = full.index[40]
    sub = s.load("BTC_USDT_USDT", start=start, end=end)
    assert sub.index.min() == start
    assert sub.index.max() == end
    assert len(sub) == 21


def test_load_range_parquet_lazy(tmp_path):
    full = make_ohlcv(n=200)
    _write_csv(tmp_path, "BTC_USDT_USDT", full)
    store.to_parquet("BTC_USDT_USDT", cache_dir=tmp_path)
    s = store.OhlcvStore(tmp_path)  # prefer_parquet=True
    start = full.index[50]
    end = full.index[60]
    sub = s.load("BTC_USDT_USDT", start=start, end=end)
    assert len(sub) == 11
    assert sub.index.min() >= start
    assert sub.index.max() <= end
    # Lazy range read should NOT have populated the full-frame LRU.
    assert ("BTC_USDT_USDT", "1h") not in s.cached_keys


def test_lazy_range_matches_full_slice(tmp_path):
    full = make_ohlcv(n=200)
    _write_csv(tmp_path, "BTC_USDT_USDT", full)
    store.to_parquet("BTC_USDT_USDT", cache_dir=tmp_path)
    s = store.OhlcvStore(tmp_path)
    start, end = full.index[30], full.index[70]
    lazy = s.load("BTC_USDT_USDT", start=start, end=end)
    expected = full.loc[start:end]
    # check_freq=False: a parquet round-trip drops the DatetimeIndex.freq
    # attribute that the in-memory date_range carried; values are identical.
    pd.testing.assert_frame_equal(lazy, expected, check_freq=False)


def test_load_missing_raises(tmp_path):
    s = store.OhlcvStore(tmp_path)
    with pytest.raises(FileNotFoundError):
        s.load("NOPE_USDT_USDT")


def test_string_dates_accepted(tmp_path):
    full = make_ohlcv(n=100, start="2022-01-01")
    _write_csv(tmp_path, "BTC_USDT_USDT", full)
    s = store.OhlcvStore(tmp_path, prefer_parquet=False)
    sub = s.load("BTC_USDT_USDT", start="2022-01-01", end="2022-01-01 05:00")
    assert len(sub) == 6  # 00:00..05:00 inclusive


# --- LRU cache -----------------------------------------------------------
def test_cache_hit_avoids_reread(tmp_path, monkeypatch):
    _write_csv(tmp_path, "BTC_USDT_USDT", make_ohlcv(n=50))
    s = store.OhlcvStore(tmp_path)
    calls = {"n": 0}
    real = s._read_full

    def counted(symbol, interval):
        calls["n"] += 1
        return real(symbol, interval)

    monkeypatch.setattr(s, "_read_full", counted)
    s.load("BTC_USDT_USDT")
    s.load("BTC_USDT_USDT")
    s.load("BTC_USDT_USDT")
    assert calls["n"] == 1  # only the first miss reads disk


def test_use_cache_false_always_reads(tmp_path, monkeypatch):
    _write_csv(tmp_path, "BTC_USDT_USDT", make_ohlcv(n=50))
    s = store.OhlcvStore(tmp_path)
    calls = {"n": 0}
    real = s._read_full

    def counted(symbol, interval):
        calls["n"] += 1
        return real(symbol, interval)

    monkeypatch.setattr(s, "_read_full", counted)
    s.load("BTC_USDT_USDT", use_cache=False)
    s.load("BTC_USDT_USDT", use_cache=False)
    assert calls["n"] == 2
    assert s.cached_keys == []


def test_lru_eviction(tmp_path):
    for sym in ("A", "B", "C"):
        _write_csv(tmp_path, f"{sym}_USDT_USDT", make_ohlcv(n=10))
    s = store.OhlcvStore(tmp_path, maxsize=2)
    s.load("A_USDT_USDT")
    s.load("B_USDT_USDT")
    s.load("C_USDT_USDT")  # evicts A (LRU)
    keys = {k[0] for k in s.cached_keys}
    assert keys == {"B_USDT_USDT", "C_USDT_USDT"}


def test_lru_move_to_end_on_access(tmp_path):
    for sym in ("A", "B", "C"):
        _write_csv(tmp_path, f"{sym}_USDT_USDT", make_ohlcv(n=10))
    s = store.OhlcvStore(tmp_path, maxsize=2)
    s.load("A_USDT_USDT")
    s.load("B_USDT_USDT")
    s.load("A_USDT_USDT")  # touch A -> B is now LRU
    s.load("C_USDT_USDT")  # evicts B
    keys = {k[0] for k in s.cached_keys}
    assert keys == {"A_USDT_USDT", "C_USDT_USDT"}


def test_clear_cache(tmp_path):
    _write_csv(tmp_path, "BTC_USDT_USDT", make_ohlcv(n=10))
    s = store.OhlcvStore(tmp_path)
    s.load("BTC_USDT_USDT")
    assert s.cached_keys
    s.clear_cache()
    assert s.cached_keys == []


def test_available_symbols(tmp_path):
    _write_csv(tmp_path, "BTC_USDT_USDT", make_ohlcv(n=10))
    _write_csv(tmp_path, "ETH_USDT_USDT", make_ohlcv(n=10))
    store.to_parquet("ETH_USDT_USDT", cache_dir=tmp_path)
    s = store.OhlcvStore(tmp_path)
    assert s.available_symbols() == ["BTC_USDT_USDT", "ETH_USDT_USDT"]


def test_prefer_parquet_false_uses_csv(tmp_path):
    df = make_ohlcv(n=30)
    _write_csv(tmp_path, "BTC_USDT_USDT", df)
    store.to_parquet("BTC_USDT_USDT", cache_dir=tmp_path)
    s = store.OhlcvStore(tmp_path, prefer_parquet=False)
    # Even with a range query, prefer_parquet=False uses the full-read+slice path.
    sub = s.load("BTC_USDT_USDT", start=df.index[5], end=df.index[10])
    assert len(sub) == 6
    assert s.cached_keys == [("BTC_USDT_USDT", "1h")]  # full frame was cached


# --- helpers / CLI -------------------------------------------------------
def test_to_utc_ts_naive_and_aware():
    naive = store._to_utc_ts("2022-01-01")
    assert naive.tzinfo is not None and str(naive.tz) == "UTC"
    aware = store._to_utc_ts(pd.Timestamp("2022-01-01", tz="US/Eastern"))
    assert str(aware.tz) == "UTC"


def test_cli_convert(tmp_path, capsys):
    _write_csv(tmp_path, "BTC_USDT_USDT", make_ohlcv(n=20))
    rc = store.main(["--cache-dir", str(tmp_path), "--convert"])
    assert rc == 0
    assert (tmp_path / "BTC_USDT_USDT_1h.parquet").exists()
    assert "Converted" in capsys.readouterr().out


def test_cli_requires_convert(tmp_path):
    with pytest.raises(SystemExit):
        store.main(["--cache-dir", str(tmp_path)])
