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

import pandas as pd

# Accepted source names for each canonical column (lower-cased on lookup).
_TS_ALIASES = ("timestamp", "time", "date", "datetime", "open_time", "ts", "unix")
_COL_ALIASES = {
    "open": ("open", "o", "open_price"),
    "high": ("high", "h", "high_price"),
    "low": ("low", "l", "low_price"),
    "close": ("close", "c", "close_price", "last"),
    "volume": ("volume", "v", "vol", "base_volume", "volume_base"),
}
_REQUIRED = ("open", "high", "low", "close", "volume")


def _parse_timestamp(s: pd.Series) -> pd.DatetimeIndex:
    """Parse a timestamp column that may be epoch ms / s / ISO strings."""
    if pd.api.types.is_numeric_dtype(s):
        v = s.astype("int64")
        med = v.abs().median()
        # Heuristic by magnitude: ns > ms > µs > s
        if med > 1e17:
            unit = "ns"
        elif med > 1e14:
            unit = "us"
        elif med > 1e11:
            unit = "ms"
        else:
            unit = "s"
        return pd.to_datetime(v, unit=unit, utc=True)
    return pd.to_datetime(s, utc=True)


class DataQualityError(ValueError):
    """Raised when a loaded OHLCV frame fails validation under ``on_error='raise'``.

    Carries the underlying :class:`data.quality.QualityReport` on ``.report`` so
    callers can inspect the specific issues programmatically.
    """

    def __init__(self, message: str, report):
        super().__init__(message)
        self.report = report


def _run_validation(df: pd.DataFrame, path: Path, *, interval: str, on_error: str) -> None:
    """Validate ``df`` and act per ``on_error``.

    Imported lazily so callers that never opt into validation don't pull in
    data.quality.
    """
    import warnings

    from data.quality import validate_ohlcv

    if on_error not in ("raise", "warn", "ignore"):
        raise ValueError(f"on_error must be 'raise', 'warn', or 'ignore'; got {on_error!r}")

    report = validate_ohlcv(df, interval=interval, symbol=path.stem)
    if on_error == "ignore":
        return

    if not report.ok:
        detail = "; ".join(f"{i.code}: {i.message}" for i in report.errors)
        msg = f"{path.name} failed data-quality validation — {detail}"
        if on_error == "raise":
            raise DataQualityError(msg, report)
        warnings.warn(msg, stacklevel=3)
    elif on_error == "warn" and report.warnings:
        detail = "; ".join(f"{i.code}: {i.message}" for i in report.warnings)
        warnings.warn(f"{path.name} data-quality warnings — {detail}", stacklevel=3)


def load_ohlcv_csv(
    path: str | Path,
    *,
    validate: bool = False,
    interval: str = "1h",
    on_error: str = "raise",
) -> pd.DataFrame:
    """
    Load an OHLCV CSV/Parquet file into the engine's canonical format.

    Robust to: column-name casing, alias names, epoch-ms/s or ISO timestamps,
    unsorted rows, and duplicate timestamps (last wins). Raises ValueError if
    a required OHLCV column or a timestamp column cannot be found.

    When ``validate`` is True the cleaned frame is run through
    :func:`data.quality.validate_ohlcv` (after the sort/dedupe/dropna cleaning,
    so the check targets the *continuity/structure* problems cleaning can't fix
    — gaps, >20% jumps, OHLC-ordering, zero/negative volume). ``on_error``
    controls what happens when error-severity issues are found:

    * ``"raise"`` (default) — raise :class:`DataQualityError`.
    * ``"warn"``  — emit a :class:`UserWarning` and return the frame anyway.
    * ``"ignore"`` — return the frame; the report is discarded.

    Warning-severity issues (gaps, jumps, zero-volume) never raise; they are
    surfaced via ``warnings.warn`` only when ``on_error`` is ``"warn"``.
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
    out = out.apply(pd.to_numeric, errors="coerce")

    # Clean: sort, dedupe (last wins), drop rows with any NaN OHLCV
    out = out.sort_index()
    out = out[~out.index.duplicated(keep="last")]
    out = out.dropna(how="any")

    if out.empty:
        raise ValueError(f"{path.name} contained no valid OHLCV rows after cleaning")

    if validate:
        _run_validation(out, path, interval=interval, on_error=on_error)

    return out


def load_multiple_csv(
    directory: str | Path,
    symbols: list[str],
    timeframe: str = "1h",
    *,
    validate: bool = False,
    on_error: str = "raise",
) -> dict[str, pd.DataFrame]:
    """
    Load several symbols from a directory. Looks for files named like
    ``{SANITISED_SYMBOL}_{timeframe}.csv`` (or .parquet), matching the cache
    naming used by data.fetcher. Missing files are skipped (logged via print).

    ``validate`` / ``on_error`` are forwarded to :func:`load_ohlcv_csv`;
    ``timeframe`` doubles as the validation interval.
    """
    directory = Path(directory)
    out: dict[str, pd.DataFrame] = {}
    for sym in symbols:
        stem = f"{sym.replace('/', '_').replace(':', '_')}_{timeframe}"
        for ext in (".csv", ".parquet", ".pq"):
            f = directory / f"{stem}{ext}"
            if f.exists():
                out[sym] = load_ohlcv_csv(
                    f, validate=validate, interval=timeframe, on_error=on_error
                )
                break
        else:
            print(f"[csv_loader] no data file for {sym} ({stem}.*) in {directory}")
    return out
