"""Tests for data.backfill — incremental, gap-aware OHLCV cache updates.

The exchange call is injected, so every test is deterministic and offline.
"""

from __future__ import annotations

import csv

import pytest

from data import backfill

STEP = backfill.interval_ms("1h")
START = backfill._to_ms("2022-01-01")


def _row(open_ms: int, price: float = 100.0) -> list:
    """A minimal Binance-style kline row [openTime, o, h, l, c, v]."""
    return [open_ms, price, price + 1, price - 1, price, 10.0]


def _make_fetcher(open_ms_available, page_limit=1000):
    """Build a fake fetch_page over a fixed set of available open-times.

    Returns up to ``page_limit`` rows at or after the cursor, mimicking
    Binance's forward pagination.
    """
    avail = sorted(open_ms_available)

    def fetch_page(symbol, interval, cursor_ms):
        page = [_row(t) for t in avail if t >= cursor_ms]
        return page[:page_limit]

    return fetch_page


def _write_cache(path, open_ms_list):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(backfill.OHLCV_HEADER)
        for t in open_ms_list:
            w.writerow([t, 100.0, 101.0, 99.0, 100.0, 10.0])


# --- pure helpers --------------------------------------------------------
def test_interval_ms_known_and_unknown():
    assert backfill.interval_ms("1h") == 3_600_000
    with pytest.raises(ValueError):
        backfill.interval_ms("7z")


def test_resume_from_empty_uses_default():
    assert backfill.resume_from_ms([], "1h", START) == START


def test_resume_from_last_plus_step():
    cached = [START, START + STEP, START + 2 * STEP]
    assert backfill.resume_from_ms(cached, "1h", START) == START + 3 * STEP


def test_read_cached_open_ms_missing(tmp_path):
    assert backfill.read_cached_open_ms(tmp_path / "nope.csv") == []


def test_read_cached_open_ms_sorted_unique(tmp_path):
    path = tmp_path / "X_1h.csv"
    _write_cache(path, [START + STEP, START, START, START + 2 * STEP])
    assert backfill.read_cached_open_ms(path) == [
        START,
        START + STEP,
        START + 2 * STEP,
    ]


def test_find_gap_ranges_contiguous():
    cached = [START, START + STEP, START + 2 * STEP]
    assert backfill.find_gap_ranges(cached, "1h") == []


def test_find_gap_ranges_with_hole():
    # Missing the two bars between index 0 and index 3.
    cached = [START, START + 3 * STEP]
    gaps = backfill.find_gap_ranges(cached, "1h")
    assert gaps == [(START + STEP, START + 2 * STEP)]


def test_merge_rows_dedupes_against_existing():
    existing = [START, START + STEP]
    pages = [_row(START), _row(START + STEP), _row(START + 2 * STEP)]
    added, n = backfill.merge_rows(existing, pages)
    assert n == 1
    assert [r[0] for r in added] == [START + 2 * STEP]


def test_merge_rows_sorts_and_dedupes_within_pages():
    pages = [_row(START + 2 * STEP), _row(START), _row(START)]
    added, n = backfill.merge_rows([], pages)
    assert [r[0] for r in added] == [START, START + 2 * STEP]
    assert n == 2


# --- fetch_forward -------------------------------------------------------
def test_fetch_forward_stops_at_now():
    avail = [START + i * STEP for i in range(10)]
    fetcher = _make_fetcher(avail)
    now = START + 5 * STEP
    rows = backfill.fetch_forward("X", "1h", START, fetcher, now_ms=now)
    # Single short page (<1000) ends pagination; rows capped by availability.
    assert all(r[0] < now + STEP for r in rows[:6])
    assert len(rows) >= 5


def test_fetch_forward_paginates_multiple_pages():
    avail = [START + i * STEP for i in range(2500)]
    fetcher = _make_fetcher(avail, page_limit=1000)
    now = START + 2500 * STEP
    rows = backfill.fetch_forward("X", "1h", START, fetcher, now_ms=now)
    seen = {r[0] for r in rows}
    assert len(seen) == 2500


def test_fetch_forward_empty_page_breaks():
    fetcher = _make_fetcher([])  # nothing available
    rows = backfill.fetch_forward("X", "1h", START, fetcher, now_ms=START + 99 * STEP)
    assert rows == []


# --- update_symbol (orchestrator) ---------------------------------------
def test_update_symbol_incremental_appends(tmp_path):
    path = tmp_path / "BTC_USDT_USDT_1h.csv"
    _write_cache(path, [START, START + STEP, START + 2 * STEP])
    # Exchange has 3 cached + 2 new bars.
    avail = [START + i * STEP for i in range(5)]
    fetcher = _make_fetcher(avail)
    now = START + 5 * STEP
    res = backfill.update_symbol(
        "BTC_USDT_USDT",
        "1h",
        fetcher,
        cache_dir=tmp_path,
        default_start_ms=START,
        now_ms=now,
    )
    assert res["cached_before"] == 3
    assert res["added"] == 2
    assert res["resume_from_ms"] == START + 3 * STEP
    # File now holds all 5 distinct bars, still sorted/unique.
    assert backfill.read_cached_open_ms(path) == avail


def test_update_symbol_no_new_bars(tmp_path):
    path = tmp_path / "BTC_USDT_USDT_1h.csv"
    cached = [START, START + STEP]
    _write_cache(path, cached)
    fetcher = _make_fetcher(cached)
    res = backfill.update_symbol(
        "BTC_USDT_USDT",
        "1h",
        fetcher,
        cache_dir=tmp_path,
        default_start_ms=START,
        now_ms=START + 2 * STEP,
    )
    assert res["added"] == 0
    assert backfill.read_cached_open_ms(path) == cached


def test_update_symbol_full_refetch_overwrites(tmp_path):
    path = tmp_path / "BTC_USDT_USDT_1h.csv"
    _write_cache(path, [START, START + STEP, START + 2 * STEP])
    avail = [START + i * STEP for i in range(4)]
    fetcher = _make_fetcher(avail)
    res = backfill.update_symbol(
        "BTC_USDT_USDT",
        "1h",
        fetcher,
        cache_dir=tmp_path,
        default_start_ms=START,
        now_ms=START + 4 * STEP,
        full=True,
    )
    assert res["cached_before"] == 0  # cache ignored under --full
    assert res["added"] == 4
    assert backfill.read_cached_open_ms(path) == avail


def test_update_symbol_creates_cache_when_absent(tmp_path):
    avail = [START + i * STEP for i in range(3)]
    fetcher = _make_fetcher(avail)
    res = backfill.update_symbol(
        "NEW_USDT_USDT",
        "1h",
        fetcher,
        cache_dir=tmp_path,
        default_start_ms=START,
        now_ms=START + 3 * STEP,
    )
    assert res["cached_before"] == 0
    assert res["added"] == 3
    assert (tmp_path / "NEW_USDT_USDT_1h.csv").exists()


def test_update_symbol_reports_internal_gaps(tmp_path):
    path = tmp_path / "BTC_USDT_USDT_1h.csv"
    # Cache has a 1-bar hole between index 0 and 2.
    _write_cache(path, [START, START + 2 * STEP])
    fetcher = _make_fetcher([START, START + 2 * STEP])
    res = backfill.update_symbol(
        "BTC_USDT_USDT",
        "1h",
        fetcher,
        cache_dir=tmp_path,
        default_start_ms=START,
        now_ms=START + 3 * STEP,
    )
    assert res["gaps"] == [(START + STEP, START + STEP)]


# --- write/append helpers ------------------------------------------------
def test_write_then_append_roundtrip(tmp_path):
    path = tmp_path / "X_1h.csv"
    backfill.write_rows(path, [_row(START), _row(START + STEP)])
    backfill.append_rows(path, [_row(START + 2 * STEP)])
    assert backfill.read_cached_open_ms(path) == [
        START,
        START + STEP,
        START + 2 * STEP,
    ]


def test_append_rows_creates_when_absent(tmp_path):
    path = tmp_path / "X_1h.csv"
    backfill.append_rows(path, [_row(START)])
    assert backfill.read_cached_open_ms(path) == [START]
