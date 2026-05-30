"""Pure and bounded-retry tests for the live OHLCV fetcher."""
import sys
from types import SimpleNamespace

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


def test_drop_incomplete_last_removes_all_open_candles():
    df = _frame("2026-01-01 00:00", "2026-01-01 01:00", "2026-01-01 02:00")
    out = fetcher._drop_incomplete_last(
        df, "1h", now=pd.Timestamp("2026-01-01 01:30", tz="UTC"))
    assert list(out.index) == [pd.Timestamp("2026-01-01 00:00", tz="UTC")]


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


def test_fetch_ohlcv_does_not_return_incomplete_cached_bar(tmp_path, monkeypatch):
    class Exchange:
        id = "kraken"
        rateLimit = 0

        def fetch_ohlcv(self, *args, **kwargs):
            return []

    monkeypatch.setattr(fetcher, "DATA_DIR", tmp_path)
    fetcher._cache_file("kraken", "BTC/USDT", "1h", "spot").touch()
    monkeypatch.setattr(pd, "read_parquet", lambda path: _frame("2999-01-01 00:00"))
    with pytest.raises(ValueError, match="No data returned"):
        fetcher.fetch_ohlcv("BTC/USDT", exchange=Exchange())


@pytest.mark.parametrize(
    "candle",
    [
        [1704067200000, 0, 1, 1, 1, 1],
        [1704067200000, 1, 0.5, 1, 1, 1],
        [1704067200000, 1, 1, 1, 1, -1],
        [1704067200000, 1, float("inf"), 1, 1, 1],
    ],
)
def test_fetch_ohlcv_rejects_invalid_exchange_candles(tmp_path, monkeypatch, candle):
    class Exchange:
        id = "kraken"
        rateLimit = 0

        def fetch_ohlcv(self, *args, **kwargs):
            return [candle]

    monkeypatch.setattr(fetcher, "DATA_DIR", tmp_path)
    with pytest.raises(ValueError, match="invalid OHLCV"):
        fetcher.fetch_ohlcv("BTC/USDT", exchange=Exchange())


@pytest.mark.parametrize("kwargs", [{"timeframe": "0h"}, {"since_days": 0}, {"max_retries": 0}])
def test_fetch_ohlcv_rejects_invalid_arguments(kwargs):
    with pytest.raises(ValueError):
        fetcher.fetch_ohlcv("BTC/USDT", exchange=object(), **kwargs)


def test_make_exchange_reads_current_settings(monkeypatch):
    class Exchange:
        def __init__(self, config):
            self.config = config
            self.sandbox = False

        def set_sandbox_mode(self, enabled):
            self.sandbox = enabled

    monkeypatch.setitem(sys.modules, "ccxt", SimpleNamespace(bybit=Exchange))
    monkeypatch.setattr(fetcher.settings, "EXCHANGE_ID", "bybit")
    monkeypatch.setattr(fetcher.settings, "API_KEY", "reloaded-key")
    monkeypatch.setattr(fetcher.settings, "API_SECRET", "reloaded-secret")
    monkeypatch.setattr(fetcher.settings, "TESTNET", True)
    ex = fetcher._make_exchange()
    assert ex.config["apiKey"] == "reloaded-key"
    assert ex.config["secret"] == "reloaded-secret"
    assert ex.sandbox is True
