"""Pure and bounded-retry tests for the live OHLCV fetcher."""
import pandas as pd
import pytest

import data.fetcher as fetcher


def _frame(*timestamps):
    return pd.DataFrame(
        {"open": 1, "high": 1, "low": 1, "close": 1, "volume": 1},
        index=pd.to_datetime(list(timestamps), utc=True),
    )


def test_drop_incomplete_last_keeps_closed_candle():
    df = _frame("2026-01-01 00:00")
    out = fetcher._drop_incomplete_last(
        df, "1h", now=pd.Timestamp("2026-01-01 01:00", tz="UTC"))
    assert len(out) == 1


def test_drop_incomplete_last_removes_open_candle():
    df = _frame("2026-01-01 00:00")
    out = fetcher._drop_incomplete_last(
        df, "1h", now=pd.Timestamp("2026-01-01 00:30", tz="UTC"))
    assert out.empty


def test_fetch_ohlcv_bounds_retries(tmp_path, monkeypatch):
    class BrokenExchange:
        id = "kraken"
        rateLimit = 0

        def fetch_ohlcv(self, *args, **kwargs):
            raise RuntimeError("offline")

    monkeypatch.setattr(fetcher, "DATA_DIR", tmp_path)
    monkeypatch.setattr(fetcher.time, "sleep", lambda _: None)
    with pytest.raises(RuntimeError, match="after 2 attempts"):
        fetcher.fetch_ohlcv("BTC/USDT", exchange=BrokenExchange(), max_retries=2)


def test_fetch_ohlcv_does_not_delete_completed_last_bar(tmp_path, monkeypatch):
    class Exchange:
        id = "kraken"
        rateLimit = 0

        def fetch_ohlcv(self, *args, **kwargs):
            return [[1704067200000, 1, 1, 1, 1, 1]]

    monkeypatch.setattr(fetcher, "DATA_DIR", tmp_path)
    monkeypatch.setattr(pd.DataFrame, "to_parquet", lambda self, path: None)
    out = fetcher.fetch_ohlcv("BTC/USDT", exchange=Exchange())
    assert len(out) == 1
