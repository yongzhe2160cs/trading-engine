"""
API tests for the strategy backtest/optimize endpoints (app.py):
  /api/backtest and /api/optimize, plus the load_backtest_ohlcv helper that
  feeds them.

Regression target: the dashboard used to call fetch_ohlcv(since_days=365), which
both capped the window at 365 days (so a >1-year request like 2025-01-01 →
2026-05-01 could never reach its own start) and required a live exchange that is
geo-blocked/offline in many setups — surfacing as
"400: Insufficient candle count ...". The endpoints now read the local CSV cache
(data/cache), which holds full history.

Cache-dependent cases SKIP cleanly when the real OHLCV cache is absent (it is
gitignored, reproducible via data/download_binance.py). The load_backtest_ohlcv
unit tests synthesize their own tiny cache and never touch the network.
"""

import os

import pandas as pd
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

import app as appmod  # noqa: E402

CACHE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "cache")
HAVE_BTC = os.path.exists(os.path.join(CACHE, "BTC_USDT_USDT_1h.csv"))
needs_cache = pytest.mark.skipif(not HAVE_BTC, reason="real BTC OHLCV cache not present")

client = TestClient(appmod.app)


# ── load_backtest_ohlcv (no network) ─────────────────────────────────────────


def _write_hourly_csv(path, start, end):
    """Write a synthetic hourly OHLCV CSV spanning [start, end]."""
    idx = pd.date_range(start, end, freq="1h", tz="UTC")
    df = pd.DataFrame(
        {
            "timestamp": idx.strftime("%Y-%m-%d %H:%M:%S%z"),
            "open": 100.0,
            "high": 101.0,
            "low": 99.0,
            "close": 100.5,
            "volume": 1.0,
        }
    )
    df.to_csv(path, index=False)
    return len(idx)


def test_load_uses_cache_and_skips_network(tmp_path, monkeypatch):
    # Cache reaches back well before start - WARMUP_BARS, so no backfill needed.
    monkeypatch.setattr(appmod, "CACHE_DIR", str(tmp_path))
    _write_hourly_csv(tmp_path / "BTC_USDT_USDT_1h.csv", "2025-01-01", "2025-07-01")

    def _boom(*a, **k):  # network must NOT be touched
        raise AssertionError("backfill/network should not be called when cache covers range")

    monkeypatch.setattr(appmod, "_backfill_from_binance", _boom)
    monkeypatch.setattr(appmod, "fetch_ohlcv", _boom)

    start = pd.to_datetime("2025-06-01", utc=True)
    end = pd.to_datetime("2025-06-20", utc=True)
    df = appmod.load_backtest_ohlcv("BTC/USDT:USDT", "1h", start, end)
    assert df.index[0] <= start - pd.Timedelta(hours=appmod.WARMUP_BARS)
    assert len(df.loc[start:end]) > 50


def test_load_backfills_when_cache_missing(tmp_path, monkeypatch):
    # Empty cache dir → must attempt the Binance backfill, then return its frame.
    monkeypatch.setattr(appmod, "CACHE_DIR", str(tmp_path))
    sentinel = pd.DataFrame(
        {"open": [1.0], "high": [1.0], "low": [1.0], "close": [1.0], "volume": [1.0]},
        index=pd.DatetimeIndex([pd.Timestamp("2025-01-01", tz="UTC")], name="timestamp"),
    )
    calls = {}

    def _fake_backfill(symbol, timeframe, warm_start):
        calls["backfill"] = (symbol, timeframe, warm_start)
        return sentinel

    def _no_fetch(*a, **k):
        raise AssertionError("live fetcher should not run once backfill succeeds")

    monkeypatch.setattr(appmod, "_backfill_from_binance", _fake_backfill)
    monkeypatch.setattr(appmod, "fetch_ohlcv", _no_fetch)

    start = pd.to_datetime("2025-06-01", utc=True)
    end = pd.to_datetime("2025-06-20", utc=True)
    df = appmod.load_backtest_ohlcv("BTC/USDT:USDT", "1h", start, end)
    assert df is sentinel
    assert calls["backfill"][0] == "BTC/USDT:USDT"


def test_load_falls_back_to_fetcher_when_offline(tmp_path, monkeypatch):
    # No cache and backfill fails (offline) → windowed live fetch, since_days
    # computed from the requested start (not a fixed 365).
    monkeypatch.setattr(appmod, "CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(appmod, "_backfill_from_binance", lambda *a, **k: None)
    captured = {}

    def _fake_fetch(symbol, timeframe, since_days):
        captured["since_days"] = since_days
        return pd.DataFrame()

    monkeypatch.setattr(appmod, "fetch_ohlcv", _fake_fetch)

    start = pd.to_datetime("2025-01-01", utc=True)
    end = pd.to_datetime("2026-05-01", utc=True)
    appmod.load_backtest_ohlcv("BTC/USDT:USDT", "1h", start, end)
    # 2025-01-01 is well over a year ago relative to "now"; the window must span it.
    assert captured["since_days"] > 365


def test_binance_spot_symbol():
    assert appmod._binance_spot_symbol("BTC/USDT:USDT") == "BTCUSDT"
    assert appmod._binance_spot_symbol("ETH/USDT") == "ETHUSDT"


# ── /api/backtest end-to-end against the real cache ──────────────────────────


@needs_cache
def test_backtest_headline_long_range():
    # The exact range from the bug report — used to 400, must now run.
    r = client.post(
        "/api/backtest",
        json={
            "symbol": "BTC/USDT",
            "timeframe": "1h",
            "start_date": "2025-01-01",
            "end_date": "2026-05-01",
        },
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert "metrics" in body and "trades" in body
    assert body["metrics"]["total_trades"] >= 0
    assert len(body["charts"]["price"]) > 1000  # full range loaded, not a 365d stub


@needs_cache
def test_backtest_short_range_under_30_days():
    r = client.post(
        "/api/backtest",
        json={
            "symbol": "BTC/USDT",
            "timeframe": "1h",
            "start_date": "2025-06-01",
            "end_date": "2025-06-20",
        },
    )
    assert r.status_code == 200, r.text


@needs_cache
def test_backtest_future_end_date_clamps_to_available():
    r = client.post(
        "/api/backtest",
        json={
            "symbol": "BTC/USDT",
            "timeframe": "1h",
            "start_date": "2025-01-01",
            "end_date": "2027-12-31",
        },
    )
    assert r.status_code == 200, r.text


@needs_cache
def test_backtest_before_cache_returns_400():
    # Range entirely before any cached data → genuine 400 (now surfaced as 400,
    # not wrapped into a 500), with a helpful message.
    r = client.post(
        "/api/backtest",
        json={
            "symbol": "BTC/USDT",
            "timeframe": "1h",
            "start_date": "2017-01-01",
            "end_date": "2017-06-01",
        },
    )
    assert r.status_code == 400, r.text
    assert "Insufficient candle count" in r.json()["detail"]
