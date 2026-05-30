"""
CSV / Parquet OHLCV loader — dependency-light (no ccxt).

Lets the backtester run on real historical data exported from any source
(exchange dumps, TradingView, data vendors) without a live API connection.
Produces the same DataFrame shape as data.fetcher.fetch_ohlcv:
    index = tz-aware UTC DatetimeIndex (name "timestamp")
    columns = [open, high, low, close, volume]
"""
from __future__ import annotations
from pathlib import Path

import numpy as np
import pandas as pd

# Accepted source names for each canonical column (lower-cased on lookup).
_TS_ALIASES  = ("timestamp", "time", "date", "datetime", "open_time", "ts", "unix")
_COL_ALIASES = {
    "open":   ("open", "o", "open_price"),
    "high":   ("high", "h", "high_price"),
    "low":    ("low", "l", "low_price"),
    "close":  ("close", "c", "close_price", "last"),
    "volume": ("volume", "v", "vol", "base_volume", "volume_base"),
}
_REQUIRED = ("open", "high", "low", "close", "volume")


def _parse_timestamp(s: pd.Series) -> pd.DatetimeIndex:
    """Parse a timestamp column that may be epoch ms / s / ISO strings."""
    if pd.api.types.is_numeric_dtype(s):
        v = s.astype("int64")
        med = v.abs().median()
        # Heuristic by magnitude: ns > ms > µs > s
        if   med > 1e17: unit = "ns"
        elif med > 1e14: unit = "us"
        elif med > 1e11: unit = "ms"
        else:            unit = "s"
        return pd.to_datetime(v, unit=unit, utc=True)
    return pd.to_datetime(s, utc=True)


def load_ohlcv_csv(path: str | Path) -> pd.DataFrame:
    """
    Load an OHLCV CSV/Parquet file into the engine's canonical format.

    Robust to: column-name casing, alias names, epoch-ms/s or ISO timestamps,
    unsorted rows, and duplicate timestamps (last wins). Raises ValueError if
    a required OHLCV column or a timestamp column cannot be found.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")

    if path.suffix.lower() in (".parquet", ".pq"):
        df = pd.read_parquet(path)
        if not isinstance(df.index, pd.DatetimeIndex):
            df = df.reset_index()
    else:
        df = pd.read_csv(path)

    # Normalise column names
    df.columns = [str(c).strip().lower() for c in df.columns]

    # Locate timestamp: a column alias, else an existing datetime index
    ts_col = next((c for c in df.columns if c in _TS_ALIASES), None)
    if ts_col is not None:
        idx = _parse_timestamp(df[ts_col])
        df = df.drop(columns=[ts_col])
    elif isinstance(df.index, pd.DatetimeIndex):
        idx = df.index.tz_localize("UTC") if df.index.tz is None else df.index.tz_convert("UTC")
    else:
        raise ValueError(
            f"No timestamp column found in {path.name}. "
            f"Expected one of {_TS_ALIASES} or a DatetimeIndex."
        )

    # Map OHLCV aliases → canonical names
    rename: dict[str, str] = {}
    for canon, aliases in _COL_ALIASES.items():
        src = next((c for c in df.columns if c in aliases), None)
        if src is not None:
            rename[src] = canon
    df = df.rename(columns=rename)

    missing = [c for c in _REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name} missing required column(s): {missing}")

    out = df[list(_REQUIRED)].copy()
    out.index = pd.DatetimeIndex(idx, name="timestamp")
    if out.index.isna().any():
        raise ValueError(f"{path.name} contained invalid timestamps")
    out = out.apply(pd.to_numeric, errors="coerce")

    # Clean: sort, dedupe (last wins), drop rows with any NaN OHLCV
    out = out.sort_index()
    out = out[~out.index.duplicated(keep="last")]
    out = out.dropna(how="any")

    if out.empty:
        raise ValueError(f"{path.name} contained no valid OHLCV rows after cleaning")
    prices = out[["open", "high", "low", "close"]]
    invalid = (
        ~np.isfinite(out).all(axis=1)
        | (prices <= 0).any(axis=1)
        | (out["volume"] < 0)
        | (out["high"] < prices[["open", "low", "close"]].max(axis=1))
        | (out["low"] > prices[["open", "high", "close"]].min(axis=1))
    )
    if invalid.any():
        raise ValueError(f"{path.name} contained {int(invalid.sum())} invalid OHLCV row(s)")
    return out


def load_multiple_csv(directory: str | Path, symbols: list[str],
                      timeframe: str = "1h") -> dict[str, pd.DataFrame]:
    """
    Load several symbols from a directory. Looks for files named like
    ``{SANITISED_SYMBOL}_{timeframe}.csv`` (or .parquet), matching the cache
    naming used by data.fetcher. Missing files are skipped (logged via print).
    """
    directory = Path(directory)
    out: dict[str, pd.DataFrame] = {}
    for sym in symbols:
        stem = f"{sym.replace('/', '_').replace(':', '_')}_{timeframe}"
        for ext in (".csv", ".parquet", ".pq"):
            f = directory / f"{stem}{ext}"
            if f.exists():
                out[sym] = load_ohlcv_csv(f)
                break
        else:
            print(f"[csv_loader] no data file for {sym} ({stem}.*) in {directory}")
    return out
