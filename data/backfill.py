#!/usr/bin/env python3
"""Incremental, gap-aware updates for the cached OHLCV data.

:mod:`data.download_binance` always paginates from ``--start`` to now and
rewrites the whole CSV. That is wasteful once a multi-year history is already on
disk: a daily refresh re-downloads ~40k candles to append a handful of new ones.

This module adds an *incremental* path. It reads the existing cache, resumes the
fetch from just after the last complete bar, merges + dedupes, and writes back.
The exchange call is injected as a ``fetch_page`` callable so the merge/resume
logic is pure and unit-testable with no network.

CLI::

    python -m data.backfill --symbols BTCUSDT ETHUSDT --interval 1h
    python -m data.backfill --symbols BTCUSDT --full   # ignore cache, full refetch
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import pandas as pd

CACHE_DIR = Path(__file__).resolve().parent / "cache"
OHLCV_HEADER = ("timestamp", "open", "high", "low", "close", "volume")

# Interval -> milliseconds. Mirrors data.download_binance._INTERVAL_MS.
INTERVAL_MS = {
    "1m": 60_000,
    "5m": 300_000,
    "15m": 900_000,
    "30m": 1_800_000,
    "1h": 3_600_000,
    "4h": 14_400_000,
    "1d": 86_400_000,
}

# A page row is the Binance kline list: [openTime, o, h, l, c, v, ...].
Row = list
FetchPage = Callable[[str, str, int], list]


def interval_ms(interval: str) -> int:
    try:
        return INTERVAL_MS[interval]
    except KeyError:
        raise ValueError(
            f"unknown interval {interval!r}; expected one of {sorted(INTERVAL_MS)}"
        ) from None


def read_cached_open_ms(path: Path) -> list[int]:
    """Return the sorted, de-duplicated open-time(ms) column of a cached CSV.

    Empty list if the file is missing or has no data rows. Reads only the
    timestamp column — cheap even for large files.
    """
    if not path.exists():
        return []
    df = pd.read_csv(path, usecols=["timestamp"])
    if df.empty:
        return []
    return sorted({int(v) for v in df["timestamp"].to_numpy()})


def resume_from_ms(open_ms: list[int], interval: str, default_start_ms: int) -> int:
    """Compute the open-time to resume fetching from.

    With cached bars, resume one interval after the last one. With an empty
    cache, start from ``default_start_ms``.
    """
    if not open_ms:
        return default_start_ms
    return open_ms[-1] + interval_ms(interval)


def find_gap_ranges(open_ms: list[int], interval: str) -> list[tuple[int, int]]:
    """Return ``(start_ms, end_ms)`` open-time ranges that are missing internally.

    Each range is the span of absent bars *between* two present bars (exclusive
    of the present bars). Useful for targeted re-fetches of exchange-downtime
    holes. Returns an empty list when the series is contiguous.
    """
    step = interval_ms(interval)
    gaps: list[tuple[int, int]] = []
    for a, b in zip(open_ms, open_ms[1:]):
        if b - a > step:
            gaps.append((a + step, b - step))
    return gaps


def merge_rows(existing: list[int], new_pages: list[Row]) -> tuple[list[Row], int]:
    """Merge fetched ``new_pages`` rows over a set of existing open-times.

    Returns ``(added_rows_sorted, n_added)`` — only rows whose open-time is not
    already cached, sorted by open-time and de-duplicated within the new pages.
    The caller appends these to the cache; existing rows are untouched.
    """
    have = set(existing)
    by_open: dict[int, Row] = {}
    for row in new_pages:
        t = int(row[0])
        if t not in have:
            by_open[t] = row
    added = [by_open[t] for t in sorted(by_open)]
    return added, len(added)


def _now_ms() -> int:
    return int(datetime.now(timezone.utc).timestamp() * 1000)


def fetch_forward(
    symbol: str,
    interval: str,
    start_ms: int,
    fetch_page: FetchPage,
    *,
    now_ms: int | None = None,
    page_limit: int = 1000,
) -> list[Row]:
    """Page forward from ``start_ms`` to ``now`` using the injected fetcher.

    ``fetch_page(symbol, interval, cursor_ms)`` must return a list of kline rows
    (possibly empty). Stops when a page is empty or shorter than ``page_limit``
    (i.e. the present has been reached). ``now_ms`` is injectable for tests.
    """
    step = interval_ms(interval)
    end = now_ms if now_ms is not None else _now_ms()
    rows: list[Row] = []
    cursor = start_ms
    while cursor < end:
        page = fetch_page(symbol, interval, cursor)
        if not page:
            break
        rows.extend(page)
        cursor = int(page[-1][0]) + step
        if len(page) < page_limit:
            break
    return rows


def write_rows(path: Path, rows: list[Row]) -> None:
    """Write ``rows`` to ``path`` as a fresh OHLCV CSV (header + 6 columns)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(OHLCV_HEADER)
        for k in rows:
            w.writerow([k[0], k[1], k[2], k[3], k[4], k[5]])


def append_rows(path: Path, rows: list[Row]) -> None:
    """Append ``rows`` to an existing CSV (no header). Creates it if absent."""
    if not path.exists():
        write_rows(path, rows)
        return
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        for k in rows:
            w.writerow([k[0], k[1], k[2], k[3], k[4], k[5]])


def update_symbol(
    symbol_label: str,
    interval: str,
    fetch_page: FetchPage,
    *,
    cache_dir: Path | str = CACHE_DIR,
    default_start_ms: int,
    now_ms: int | None = None,
    full: bool = False,
) -> dict:
    """Incrementally update one cached symbol; return a small result summary.

    ``symbol_label`` is the on-disk label (e.g. ``BTC_USDT_USDT``). When
    ``full`` is True, ignores the cache and refetches from ``default_start_ms``.
    """
    cache_dir = Path(cache_dir)
    path = cache_dir / f"{symbol_label}_{interval}.csv"

    cached = [] if full else read_cached_open_ms(path)
    start = default_start_ms if full else resume_from_ms(cached, interval, default_start_ms)

    fetched = fetch_forward(symbol_label, interval, start, fetch_page, now_ms=now_ms)
    added, n_added = merge_rows(cached, fetched)

    if full:
        write_rows(path, added)
    elif added:
        append_rows(path, added)

    return {
        "symbol": symbol_label,
        "interval": interval,
        "cached_before": len(cached),
        "added": n_added,
        "resume_from_ms": start,
        "gaps": find_gap_ranges(cached, interval) if cached else [],
        "path": str(path),
    }


def _to_ms(date_str: str) -> int:
    dt = datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Incrementally update cached OHLCV from Binance Vision."
    )
    ap.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT", "SOLUSDT"])
    ap.add_argument("--interval", default="1h")
    ap.add_argument("--start", default="2021-01-01", help="full-refetch start date")
    ap.add_argument("--cache-dir", default=str(CACHE_DIR))
    ap.add_argument("--full", action="store_true", help="ignore cache, full refetch")
    args = ap.parse_args(argv)

    # Reuse the real fetch + symbol labelling from download_binance.
    from data.download_binance import PERP_LABEL, _fetch_page

    default_start_ms = _to_ms(args.start)
    cache_dir = Path(args.cache_dir)
    for sym in args.symbols:
        label = PERP_LABEL.get(sym, sym)
        result = update_symbol(
            label,
            args.interval,
            _fetch_page,
            cache_dir=cache_dir,
            default_start_ms=default_start_ms,
            full=args.full,
        )
        print(
            f"{label:18s} +{result['added']:5d} new "
            f"(had {result['cached_before']}, {len(result['gaps'])} internal gap(s))"
        )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
