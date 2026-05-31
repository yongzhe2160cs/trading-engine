#!/usr/bin/env python3
"""A fast read layer over the cached OHLCV data.

The on-disk cache is written as CSV by :mod:`data.download_binance`, but CSV is
slow to parse and large on disk. :class:`OhlcvStore` adds three things on top of
that cache without changing how it is downloaded:

* **Parquet** — :func:`to_parquet` converts a CSV once; subsequent loads read the
  parquet (~10x smaller, far faster to parse). The store prefers parquet when
  present and silently falls back to CSV.
* **Lazy range loading** — ``load(symbol, start=, end=)`` against a parquet pushes
  the timestamp predicate down to the parquet reader, so only the requested rows
  are materialised instead of the whole multi-year history.
* **LRU window cache** — full frames are kept in a small in-memory LRU so repeated
  backtests over the same symbol don't re-read disk; range requests slice the
  cached frame.

This is intentionally separate from :class:`core.data_manager.DataManager` (which
*fetches* from an exchange). The two use different file-name namespaces
(``BTC_USDT_USDT_1h.parquet`` here vs ``kraken_spot_BTC_USDT_1h.parquet`` there)
and never collide.

CLI::

    python -m data.store --convert            # build parquet for every cached csv
    python -m data.store --convert --overwrite
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
from pathlib import Path

import pandas as pd

CACHE_DIR = Path(__file__).resolve().parent / "cache"
OHLCV_COLUMNS = ("open", "high", "low", "close", "volume")
INDEX_NAME = "timestamp"


def _read_file(path: Path) -> pd.DataFrame:
    """Read one cache file (``.csv`` or ``.parquet``) into canonical shape.

    Canonical = UTC ``DatetimeIndex`` named ``timestamp`` + numeric OHLCV
    columns, sorted ascending — matching :func:`data.csv_loader.load_ohlcv`.
    """
    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
        if INDEX_NAME in df.columns:
            df = df.set_index(INDEX_NAME)
    else:
        df = pd.read_csv(path)
        ts = df[INDEX_NAME]
        if pd.api.types.is_numeric_dtype(ts):
            df[INDEX_NAME] = pd.to_datetime(ts, unit="ms", utc=True)
        else:
            df[INDEX_NAME] = pd.to_datetime(ts, utc=True)
        df = df.set_index(INDEX_NAME)
    df = df.sort_index()
    # Normalise to nanosecond resolution: pandas 2.x preserves unit="ms" as
    # datetime64[ms], which makes .loc[start:end] and parquet predicate
    # pushdown (compared against ns Timestamps) silently return nothing.
    if isinstance(df.index, pd.DatetimeIndex):
        df.index = df.index.as_unit("ns")
    for col in OHLCV_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def _to_utc_ts(value) -> pd.Timestamp:
    """Coerce a date-ish value to a UTC :class:`pandas.Timestamp`."""
    ts = pd.Timestamp(value)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def to_parquet(
    symbol: str,
    interval: str = "1h",
    *,
    cache_dir: Path | str = CACHE_DIR,
    overwrite: bool = False,
) -> Path:
    """Convert a cached CSV to parquet (once) and return the parquet path.

    No-op (returns the existing path) when the parquet is already present and
    ``overwrite`` is False. Raises ``FileNotFoundError`` if the source CSV is
    missing.
    """
    cache_dir = Path(cache_dir)
    pq = cache_dir / f"{symbol}_{interval}.parquet"
    if pq.exists() and not overwrite:
        return pq
    csv = cache_dir / f"{symbol}_{interval}.csv"
    if not csv.exists():
        raise FileNotFoundError(
            f"No CSV to convert at {csv}. "
            f"Run: python -m data.download_binance --symbols {symbol}"
        )
    df = _read_file(csv)
    df.to_parquet(pq)
    return pq


def convert_all(
    interval: str = "1h",
    *,
    cache_dir: Path | str = CACHE_DIR,
    overwrite: bool = False,
) -> list[Path]:
    """Convert every cached ``*_{interval}.csv`` to parquet."""
    cache_dir = Path(cache_dir)
    out: list[Path] = []
    for csv in sorted(cache_dir.glob(f"*_{interval}.csv")):
        symbol = csv.name[: -len(f"_{interval}.csv")]
        out.append(to_parquet(symbol, interval, cache_dir=cache_dir, overwrite=overwrite))
    return out


class OhlcvStore:
    """Cached, parquet-preferring reader for OHLCV data.

    Parameters
    ----------
    cache_dir:
        Directory holding the ``{symbol}_{interval}.{csv,parquet}`` files.
    maxsize:
        Number of full frames to keep in the in-memory LRU.
    prefer_parquet:
        When True (default) read parquet over CSV and use predicate pushdown
        for range queries.
    """

    def __init__(
        self,
        cache_dir: Path | str = CACHE_DIR,
        *,
        maxsize: int = 8,
        prefer_parquet: bool = True,
    ):
        self.cache_dir = Path(cache_dir)
        self.maxsize = maxsize
        self.prefer_parquet = prefer_parquet
        self._lru: OrderedDict[tuple[str, str], pd.DataFrame] = OrderedDict()

    # -- paths ------------------------------------------------------------
    def _parquet_path(self, symbol: str, interval: str) -> Path:
        return self.cache_dir / f"{symbol}_{interval}.parquet"

    def _csv_path(self, symbol: str, interval: str) -> Path:
        return self.cache_dir / f"{symbol}_{interval}.csv"

    # -- LRU bookkeeping --------------------------------------------------
    def _cache_get(self, key: tuple[str, str]) -> pd.DataFrame | None:
        if key not in self._lru:
            return None
        self._lru.move_to_end(key)  # mark most-recently-used
        return self._lru[key]

    def _cache_put(self, key: tuple[str, str], df: pd.DataFrame) -> None:
        self._lru[key] = df
        self._lru.move_to_end(key)
        while len(self._lru) > self.maxsize:
            self._lru.popitem(last=False)  # evict least-recently-used

    def clear_cache(self) -> None:
        self._lru.clear()

    @property
    def cached_keys(self) -> list[tuple[str, str]]:
        """Currently cached (symbol, interval) keys, LRU order (oldest first)."""
        return list(self._lru)

    # -- reads ------------------------------------------------------------
    def _read_full(self, symbol: str, interval: str) -> pd.DataFrame:
        pq = self._parquet_path(symbol, interval)
        csv = self._csv_path(symbol, interval)
        if self.prefer_parquet and pq.exists():
            return _read_file(pq)
        if csv.exists():
            return _read_file(csv)
        if pq.exists():  # parquet exists but prefer_parquet=False and no csv
            return _read_file(pq)
        raise FileNotFoundError(f"No cached data for {symbol} @ {interval} in {self.cache_dir}")

    def _read_range_parquet(
        self, path: Path, start: pd.Timestamp | None, end: pd.Timestamp | None
    ) -> pd.DataFrame:
        """Read only the requested timestamp window from a parquet file."""
        filters = []
        if start is not None:
            filters.append((INDEX_NAME, ">=", start))
        if end is not None:
            filters.append((INDEX_NAME, "<=", end))
        df = pd.read_parquet(path, filters=filters or None)
        if INDEX_NAME in df.columns:
            df = df.set_index(INDEX_NAME)
        df = df.sort_index()
        if isinstance(df.index, pd.DatetimeIndex):
            df.index = df.index.as_unit("ns")
        for col in OHLCV_COLUMNS:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        # Defensive exact-bounds slice: predicate pushdown granularity (and any
        # residual resolution mismatch) can over-return; the engine expects the
        # window to be exactly [start, end].
        return df.loc[start:end]

    @staticmethod
    def _slice(
        df: pd.DataFrame, start: pd.Timestamp | None, end: pd.Timestamp | None
    ) -> pd.DataFrame:
        if start is None and end is None:
            return df
        return df.loc[start:end]

    def load(
        self,
        symbol: str,
        interval: str = "1h",
        *,
        start=None,
        end=None,
        use_cache: bool = True,
    ) -> pd.DataFrame:
        """Load OHLCV for ``symbol`` over an optional ``[start, end]`` window.

        Fast paths, in order: (1) slice an already-cached full frame; (2) for an
        uncached range query against parquet, push the predicate down and read
        only the window; (3) read the full frame, cache it, and slice.
        """
        key = (symbol, interval)
        start_ts = _to_utc_ts(start) if start is not None else None
        end_ts = _to_utc_ts(end) if end is not None else None

        if use_cache:
            cached = self._cache_get(key)
            if cached is not None:
                return self._slice(cached, start_ts, end_ts)

        # Uncached range query: lazily read just the window from parquet.
        if (start_ts is not None or end_ts is not None) and self.prefer_parquet:
            pq = self._parquet_path(symbol, interval)
            if pq.exists():
                return self._read_range_parquet(pq, start_ts, end_ts)

        df = self._read_full(symbol, interval)
        if use_cache:
            self._cache_put(key, df)
        return self._slice(df, start_ts, end_ts)

    def available_symbols(self, interval: str = "1h") -> list[str]:
        """List cached symbols (csv or parquet) for an interval."""
        symbols: set[str] = set()
        for suffix in (".csv", ".parquet"):
            for p in self.cache_dir.glob(f"*_{interval}{suffix}"):
                symbols.add(p.name[: -len(f"_{interval}{suffix}")])
        return sorted(symbols)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="OHLCV parquet cache utilities.")
    ap.add_argument("--interval", default="1h")
    ap.add_argument("--cache-dir", default=str(CACHE_DIR))
    ap.add_argument("--convert", action="store_true", help="convert cached CSVs to parquet")
    ap.add_argument("--overwrite", action="store_true", help="re-convert even if parquet exists")
    args = ap.parse_args(argv)

    if not args.convert:
        ap.error("nothing to do; pass --convert")

    paths = convert_all(args.interval, cache_dir=Path(args.cache_dir), overwrite=args.overwrite)
    total = sum(p.stat().st_size for p in paths)
    print(f"Converted {len(paths)} file(s) to parquet ({total / 1e6:.1f} MB total).")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
