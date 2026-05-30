"""Operational input checks for the one-shot TSMOM runner."""
import pandas as pd

from run_tsmom_live import _stale_symbols


def _frame(latest):
    return pd.DataFrame({"close": [100.0]}, index=pd.DatetimeIndex([latest]))


def test_stale_symbols_rejects_old_and_future_candles():
    now = pd.Timestamp("2026-05-30T12:00:00Z")
    data = {
        "fresh": _frame(now - pd.Timedelta(hours=1)),
        "old": _frame(now - pd.Timedelta(hours=3)),
        "future": _frame(now + pd.Timedelta(minutes=10)),
    }
    assert _stale_symbols(data, now, max_age_hours=2) == ["old", "future"]
