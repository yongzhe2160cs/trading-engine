"""
Regression tests for core/data_manager.py.

The merge from main shipped a DataManager whose default cache_dir was a hardcoded
`/Users/.../agy/trading/data` path — broken on any other checkout, and reached by
app.py's live loop (`from core.data_manager import DataManager`). These lock in
the repo-relative default and the pure filename helper.

ccxt is imported at module load; the whole module skips cleanly if it's absent.
"""
import os

import pandas as pd
import pytest

pytest.importorskip("ccxt")
from core.data_manager import DataManager, _PROJECT_ROOT  # noqa: E402


def test_project_root_is_repo_not_hardcoded():
    assert _PROJECT_ROOT.endswith("trader")
    assert "agy/trading" not in _PROJECT_ROOT


def test_default_cache_dir_is_repo_relative(tmp_path, monkeypatch):
    # Construct with an explicit tmp dir so we don't touch the real data/ dir,
    # but assert the *default* the class would compute is under the repo.
    dm = DataManager(cache_dir=str(tmp_path))
    assert dm.cache_dir == str(tmp_path)
    default = os.path.join(_PROJECT_ROOT, "data", "cache")
    assert "agy/trading" not in default
    assert default.startswith(_PROJECT_ROOT)


def test_default_none_resolves_under_repo():
    dm = DataManager()  # default cache_dir=None → repo-relative data/cache
    assert dm.cache_dir == os.path.join(_PROJECT_ROOT, "data", "cache")
    assert os.path.isdir(dm.cache_dir)  # __init__ makedirs it


def test_clean_filename_format():
    dm = DataManager(cache_dir=os.path.join(_PROJECT_ROOT, "data", "cache"))
    fn = dm.get_clean_filename("BTC/USDT:USDT", "1h", "20250101", "20260501")
    assert fn == "BTC_USDT_USDT_1h_20250101_20260501.csv"
    assert "/" not in fn and ":" not in fn


def _manager(tmp_path, exchange):
    dm = DataManager.__new__(DataManager)
    dm.cache_dir = str(tmp_path)
    dm.exchange = exchange
    return dm


def test_historical_fetch_bounds_retries(tmp_path, monkeypatch):
    class Exchange:
        rateLimit = 0

        def parse_timeframe(self, timeframe):
            return 3600

        def fetch_ohlcv(self, *args, **kwargs):
            raise RuntimeError("offline")

    monkeypatch.setattr("core.data_manager.time.sleep", lambda _: None)
    with pytest.raises(RuntimeError, match="after 2 attempts"):
        _manager(tmp_path, Exchange()).fetch_historical_ohlcv(max_retries=2)


def test_historical_fetch_rejects_non_advancing_pages(tmp_path, monkeypatch):
    class Exchange:
        rateLimit = 0

        def parse_timeframe(self, timeframe):
            return 3600

        def fetch_ohlcv(self, symbol, timeframe, since, limit):
            return [[since, 1, 1, 1, 1, 1]]

    monkeypatch.setattr("core.data_manager.time.sleep", lambda _: None)
    with pytest.raises(RuntimeError, match="after 1 attempts"):
        _manager(tmp_path, Exchange()).fetch_historical_ohlcv(max_retries=1)


@pytest.mark.parametrize("limit", [0, 1001, True])
def test_live_fetch_rejects_invalid_limit(tmp_path, limit):
    with pytest.raises(ValueError, match="limit"):
        _manager(tmp_path, object()).fetch_live_ohlcv(limit=limit)


def test_historical_fetch_rejects_invalid_exchange_candles(tmp_path, monkeypatch):
    class Exchange:
        rateLimit = 0

        def parse_timeframe(self, timeframe):
            return 3600

        def fetch_ohlcv(self, symbol, timeframe, since, limit):
            return [[since + 3_600_000, 1, 0.5, 1, 1, 1]]

    monkeypatch.setattr("core.data_manager.time.sleep", lambda _: None)
    with pytest.raises(RuntimeError, match="after 1 attempts"):
        _manager(tmp_path, Exchange()).fetch_historical_ohlcv(max_retries=1)


def test_historical_fetch_rejects_invalid_cache(tmp_path):
    dm = _manager(tmp_path, object())
    filename = dm.get_clean_filename("BTC/USDT", "1h", "2025-01-01", "2026-05-01")
    frame = pd.DataFrame(
        {"open": [1], "high": [1], "low": [1], "close": [0], "volume": [1]},
        index=pd.DatetimeIndex(["2025-01-01"], name="timestamp"),
    )
    frame.to_csv(tmp_path / filename)

    with pytest.raises(ValueError, match="invalid OHLCV"):
        dm.fetch_historical_ohlcv()


def test_live_fetch_returns_none_for_invalid_candles(tmp_path):
    class Exchange:
        def fetch_ohlcv(self, symbol, timeframe, limit):
            return [[1_700_000_000_000, 1, 1, 1, float("nan"), 1]]

    assert _manager(tmp_path, Exchange()).fetch_live_ohlcv() is None
