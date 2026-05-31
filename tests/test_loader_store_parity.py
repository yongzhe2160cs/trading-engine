"""Parity between data.csv_loader.load_ohlcv_csv and data.store.OhlcvStore.load.

Both are read paths over the same cached OHLCV files but were written
independently (the loader is the dependency-light engine path; the store adds
parquet + lazy-range + an LRU). They must agree on the canonical frame — same
UTC timestamps and the same numeric OHLCV values — or a backtest's result would
silently depend on which reader it happened to use.

Note on resolution: the two readers currently return DatetimeIndexes of
*different unit* — the loader yields ``datetime64[ms, UTC]`` while the store
yields ``datetime64[ns, UTC]``. They denote the identical instants, so for the
parity assertions we normalise both indexes to nanoseconds before comparing.
``test_index_resolution_difference_is_documented`` pins that known difference so
it surfaces loudly if either reader changes it.

Deterministic, offline: frames are built via tests._ohlcv_fixtures.make_ohlcv.
"""

from __future__ import annotations

import pandas as pd

from data import csv_loader, store

from tests._ohlcv_fixtures import make_ohlcv

OHLCV = ["open", "high", "low", "close", "volume"]


def _epoch_ms(index):
    return (index - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta("1ms")


def _write_csv(cache_dir, symbol, df, interval="1h"):
    out = df.copy()
    out.insert(0, "timestamp", _epoch_ms(out.index))
    path = cache_dir / f"{symbol}_{interval}.csv"
    out.to_csv(path, index=False)
    return path


def _norm(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise the index unit so two semantically-equal frames compare equal.

    The loader and store return the same instants at different datetime
    resolutions (ns vs ms); pin both to ns for value/shape parity checks.
    """
    out = df.copy()
    out.index = out.index.as_unit("ns")
    return out


def test_csv_loader_and_store_agree(tmp_path):
    df = make_ohlcv(n=200)
    path = _write_csv(tmp_path, "BTC_USDT_USDT", df)

    via_loader = csv_loader.load_ohlcv_csv(path)
    via_store = store.OhlcvStore(tmp_path).load("BTC_USDT_USDT")

    # check_freq=False: a fresh read carries no DatetimeIndex.freq.
    pd.testing.assert_frame_equal(_norm(via_loader), _norm(via_store), check_freq=False)


def test_parity_after_parquet_conversion(tmp_path):
    df = make_ohlcv(n=150, seed=3)
    path = _write_csv(tmp_path, "ETH_USDT_USDT", df)
    via_loader = csv_loader.load_ohlcv_csv(path)

    # Convert to parquet; the store now prefers it. Must still match the loader.
    store.to_parquet("ETH_USDT_USDT", cache_dir=tmp_path)
    via_store_pq = store.OhlcvStore(tmp_path).load("ETH_USDT_USDT")

    pd.testing.assert_frame_equal(_norm(via_loader), _norm(via_store_pq), check_freq=False)


def test_canonical_shape_matches(tmp_path):
    df = make_ohlcv(n=50)
    path = _write_csv(tmp_path, "SOL_USDT_USDT", df)

    via_loader = csv_loader.load_ohlcv_csv(path)
    via_store = store.OhlcvStore(tmp_path).load("SOL_USDT_USDT")

    for frame in (via_loader, via_store):
        assert list(frame.columns) == OHLCV
        assert isinstance(frame.index, pd.DatetimeIndex)
        assert frame.index.name == "timestamp"
        assert frame.index.tz is not None
        assert str(frame.index.tz) == "UTC"


def test_parity_on_store_range_query(tmp_path):
    df = make_ohlcv(n=200)
    path = _write_csv(tmp_path, "BTC_USDT_USDT", df)
    store.to_parquet("BTC_USDT_USDT", cache_dir=tmp_path)

    start, end = df.index[40], df.index[80]
    via_loader = csv_loader.load_ohlcv_csv(path).loc[start:end]
    via_store = store.OhlcvStore(tmp_path).load("BTC_USDT_USDT", start=start, end=end)

    pd.testing.assert_frame_equal(_norm(via_loader), _norm(via_store), check_freq=False)


def test_values_identical_not_just_shape(tmp_path):
    df = make_ohlcv(n=100, seed=7)
    path = _write_csv(tmp_path, "BTC_USDT_USDT", df)

    via_loader = csv_loader.load_ohlcv_csv(path)
    via_store = store.OhlcvStore(tmp_path).load("BTC_USDT_USDT")

    for col in OHLCV:
        assert (via_loader[col].to_numpy() == via_store[col].to_numpy()).all()
    # Same instants regardless of index resolution.
    assert (via_loader.index.as_unit("ns") == via_store.index.as_unit("ns")).all()


def test_index_resolution_difference_is_documented(tmp_path):
    # Pin the known (benign) resolution difference so a future change to either
    # reader surfaces here rather than silently breaking the _norm() assumption.
    df = make_ohlcv(n=20)
    path = _write_csv(tmp_path, "BTC_USDT_USDT", df)

    via_loader = csv_loader.load_ohlcv_csv(path)
    via_store = store.OhlcvStore(tmp_path).load("BTC_USDT_USDT")

    # csv_loader keeps pandas' default ms resolution from to_datetime(unit="ms");
    # OhlcvStore normalises to ns on read (its .loc/parquet-pushdown path needs
    # it). Same instants, documented here so a change to either surfaces loudly.
    assert via_loader.index.dtype == "datetime64[ms, UTC]"
    assert via_store.index.dtype == "datetime64[ns, UTC]"
