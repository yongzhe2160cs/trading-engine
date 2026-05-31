#!/usr/bin/env python3
"""Data-quality validation for cached OHLCV frames.

Bad market data silently corrupts every downstream signal, so this module is the
single gate every OHLCV frame should pass through before it feeds a backtest or a
live trade. It checks *schema* (the columns/dtypes/index the engine assumes),
*integrity* (duplicates, NaNs, non-positive prices, OHLC ordering) and
*continuity* (missing bars and implausible price jumps).

The result is a structured :class:`QualityReport` rather than a raised exception:
callers decide whether a warning (a one-off 25% hourly candle in crypto is
normal) is fatal, while genuine schema breakage is always an ``error``.

CLI::

    python -m data.quality                # validate every cached *_1h.csv
    python -m data.quality --interval 1h --strict   # non-zero exit on any error
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from datetime import datetime

import pandas as pd

# The columns + index shape data.csv_loader.load_ohlcv guarantees and the
# backtest engine assumes. Keep in lock-step with that loader.
EXPECTED_COLUMNS: tuple[str, ...] = ("open", "high", "low", "close", "volume")
INDEX_NAME = "timestamp"

# Default: flag a >20% move inside a single 1h bar as suspicious (per the data
# engineer's brief). It's a warning, not an error — crypto really does move that
# much occasionally — but it's worth surfacing for a human eyeball.
DEFAULT_JUMP_THRESHOLD = 0.20

_INTERVAL_TO_TIMEDELTA = {
    "1m": pd.Timedelta(minutes=1),
    "5m": pd.Timedelta(minutes=5),
    "15m": pd.Timedelta(minutes=15),
    "30m": pd.Timedelta(minutes=30),
    "1h": pd.Timedelta(hours=1),
    "4h": pd.Timedelta(hours=4),
    "1d": pd.Timedelta(days=1),
}


def interval_to_timedelta(interval: str) -> pd.Timedelta:
    """Map an interval code (``"1h"``) to a :class:`pandas.Timedelta`."""
    try:
        return _INTERVAL_TO_TIMEDELTA[interval]
    except KeyError:
        raise ValueError(
            f"unknown interval {interval!r}; expected one of " f"{sorted(_INTERVAL_TO_TIMEDELTA)}"
        ) from None


@dataclass(frozen=True)
class QualityIssue:
    """A single problem found in a frame.

    ``severity`` is ``"error"`` for things that break the engine's assumptions
    (missing column, unsorted/duplicated index, NaN/negative price) and
    ``"warning"`` for things a human should look at but that are not
    intrinsically invalid (missing bars, large jumps, zero-volume candles).
    """

    code: str
    severity: str
    message: str
    count: int = 0

    def to_dict(self) -> dict:
        return {
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
            "count": self.count,
        }


@dataclass
class Gap:
    """A run of missing bars between two present timestamps."""

    start: pd.Timestamp
    end: pd.Timestamp
    missing: int

    def to_dict(self) -> dict:
        return {
            "start": self.start.isoformat(),
            "end": self.end.isoformat(),
            "missing": self.missing,
        }


@dataclass
class QualityReport:
    """The outcome of validating one OHLCV frame."""

    symbol: str | None
    interval: str
    rows: int
    start: pd.Timestamp | None
    end: pd.Timestamp | None
    issues: list[QualityIssue] = field(default_factory=list)
    gaps: list[Gap] = field(default_factory=list)

    @property
    def errors(self) -> list[QualityIssue]:
        return [i for i in self.issues if i.severity == "error"]

    @property
    def warnings(self) -> list[QualityIssue]:
        return [i for i in self.issues if i.severity == "warning"]

    @property
    def ok(self) -> bool:
        """True when no *error*-severity issues were found."""
        return not self.errors

    @property
    def missing_bars(self) -> int:
        """Total number of absent bars across all detected gaps."""
        return sum(g.missing for g in self.gaps)

    def to_dict(self) -> dict:
        return {
            "symbol": self.symbol,
            "interval": self.interval,
            "rows": self.rows,
            "start": self.start.isoformat() if self.start is not None else None,
            "end": self.end.isoformat() if self.end is not None else None,
            "ok": self.ok,
            "n_errors": len(self.errors),
            "n_warnings": len(self.warnings),
            "missing_bars": self.missing_bars,
            "issues": [i.to_dict() for i in self.issues],
            "gaps": [g.to_dict() for g in self.gaps],
        }


def find_gaps(index: pd.DatetimeIndex, interval: str) -> list[Gap]:
    """Return the runs of missing bars in ``index`` for a fixed ``interval``.

    Assumes ``index`` is sorted ascending. Any spacing larger than one interval
    is a gap; the number of missing bars is ``span / interval - 1``.
    """
    step = interval_to_timedelta(interval)
    if len(index) < 2:
        return []
    deltas = index[1:] - index[:-1]
    gaps: list[Gap] = []
    for i, delta in enumerate(deltas):
        if delta > step:
            missing = int(round(delta / step)) - 1
            if missing > 0:
                gaps.append(Gap(start=index[i], end=index[i + 1], missing=missing))
    return gaps


def validate_ohlcv(
    df: pd.DataFrame,
    *,
    interval: str = "1h",
    symbol: str | None = None,
    jump_threshold: float | None = DEFAULT_JUMP_THRESHOLD,
) -> QualityReport:
    """Validate one OHLCV frame and return a :class:`QualityReport`.

    The frame is expected in the shape :func:`data.csv_loader.load_ohlcv`
    produces: a UTC ``DatetimeIndex`` plus float ``open/high/low/close/volume``
    columns. Schema problems are reported as errors; continuity oddities
    (missing bars, large jumps, zero volume) as warnings.
    """
    issues: list[QualityIssue] = []
    gaps: list[Gap] = []

    # --- Schema -----------------------------------------------------------
    missing_cols = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing_cols:
        issues.append(
            QualityIssue(
                "missing_columns",
                "error",
                f"missing required columns: {missing_cols}",
                len(missing_cols),
            )
        )

    if not isinstance(df.index, pd.DatetimeIndex):
        issues.append(
            QualityIssue(
                "index_not_datetime",
                "error",
                f"index is {type(df.index).__name__}, expected DatetimeIndex",
            )
        )
        # Without a usable time index, continuity checks are meaningless.
        return QualityReport(
            symbol=symbol,
            interval=interval,
            rows=len(df),
            start=None,
            end=None,
            issues=issues,
            gaps=gaps,
        )

    if df.index.tz is None:
        issues.append(
            QualityIssue(
                "index_not_tz_aware",
                "error",
                "DatetimeIndex is tz-naive; expected UTC-aware",
            )
        )

    if not df.index.is_monotonic_increasing:
        issues.append(QualityIssue("index_unsorted", "error", "index is not sorted ascending"))

    n_dupes = int(df.index.duplicated().sum())
    if n_dupes:
        issues.append(
            QualityIssue(
                "duplicate_timestamps",
                "error",
                f"{n_dupes} duplicate timestamp(s)",
                n_dupes,
            )
        )

    present_cols = [c for c in EXPECTED_COLUMNS if c in df.columns]

    # Non-numeric columns are an error: the engine does float math on them.
    non_numeric = [c for c in present_cols if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        issues.append(
            QualityIssue(
                "non_numeric_columns",
                "error",
                f"non-numeric OHLCV columns: {non_numeric}",
                len(non_numeric),
            )
        )

    numeric_cols = [c for c in present_cols if c not in non_numeric]

    # --- Integrity --------------------------------------------------------
    if numeric_cols:
        n_nan = int(df[numeric_cols].isna().to_numpy().sum())
        if n_nan:
            issues.append(QualityIssue("nan_values", "error", f"{n_nan} NaN value(s)", n_nan))

    price_cols = [c for c in ("open", "high", "low", "close") if c in numeric_cols]
    if price_cols:
        nonpos = int((df[price_cols] <= 0).to_numpy().sum())
        if nonpos:
            issues.append(
                QualityIssue(
                    "non_positive_price",
                    "error",
                    f"{nonpos} non-positive price value(s)",
                    nonpos,
                )
            )

    # OHLC ordering: high must be the max and low the min of the bar.
    if {"open", "high", "low", "close"}.issubset(numeric_cols):
        hi = df[["open", "high", "low", "close"]].max(axis=1)
        lo = df[["open", "high", "low", "close"]].min(axis=1)
        bad_high = int((df["high"] < hi - 1e-9).sum())
        bad_low = int((df["low"] > lo + 1e-9).sum())
        if bad_high:
            issues.append(
                QualityIssue(
                    "high_not_max",
                    "error",
                    f"{bad_high} bar(s) where high < max(open,close,low)",
                    bad_high,
                )
            )
        if bad_low:
            issues.append(
                QualityIssue(
                    "low_not_min",
                    "error",
                    f"{bad_low} bar(s) where low > min(open,close,high)",
                    bad_low,
                )
            )

    if "volume" in numeric_cols:
        neg_vol = int((df["volume"] < 0).sum())
        if neg_vol:
            issues.append(
                QualityIssue(
                    "negative_volume",
                    "error",
                    f"{neg_vol} negative-volume bar(s)",
                    neg_vol,
                )
            )
        zero_vol = int((df["volume"] == 0).sum())
        if zero_vol:
            issues.append(
                QualityIssue(
                    "zero_volume",
                    "warning",
                    f"{zero_vol} zero-volume bar(s)",
                    zero_vol,
                )
            )

    # --- Continuity -------------------------------------------------------
    if not df.index.duplicated().any() and df.index.is_monotonic_increasing:
        gaps = find_gaps(df.index, interval)
        if gaps:
            issues.append(
                QualityIssue(
                    "missing_bars",
                    "warning",
                    f"{sum(g.missing for g in gaps)} missing bar(s) across " f"{len(gaps)} gap(s)",
                    sum(g.missing for g in gaps),
                )
            )

    if "close" in numeric_cols and jump_threshold is not None:
        ret = df["close"].pct_change().abs()
        n_jumps = int((ret > jump_threshold).sum())
        if n_jumps:
            issues.append(
                QualityIssue(
                    "price_jumps",
                    "warning",
                    f"{n_jumps} bar(s) with |return| > {jump_threshold:.0%}",
                    n_jumps,
                )
            )

    return QualityReport(
        symbol=symbol,
        interval=interval,
        rows=len(df),
        start=df.index.min() if len(df) else None,
        end=df.index.max() if len(df) else None,
        issues=issues,
        gaps=gaps,
    )


def _validate_cache(interval: str, jump_threshold: float) -> list[QualityReport]:
    """Validate every cached ``*_{interval}.csv`` (CLI helper).

    Globs ``data/cache`` and loads each file through
    :func:`data.csv_loader.load_ohlcv_csv` (the canonical loader), so the CLI
    validates exactly the frames the engine would consume.
    """
    from pathlib import Path

    from data import csv_loader

    cache_dir = Path(__file__).resolve().parent / "cache"
    reports: list[QualityReport] = []
    for path in sorted(cache_dir.glob(f"*_{interval}.csv")):
        symbol = path.name[: -len(f"_{interval}.csv")]
        try:
            df = csv_loader.load_ohlcv_csv(path)
        except (ValueError, KeyError):
            # Not an OHLCV file (e.g. a DVOL/funding series sharing the
            # *_1h.csv suffix) — skip rather than crash the whole scan.
            continue
        reports.append(
            validate_ohlcv(df, interval=interval, symbol=symbol, jump_threshold=jump_threshold)
        )
    return reports


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Validate cached OHLCV data quality.")
    ap.add_argument("--interval", default="1h")
    ap.add_argument(
        "--jump-threshold",
        type=float,
        default=DEFAULT_JUMP_THRESHOLD,
        help="flag single-bar |return| above this fraction (default 0.20)",
    )
    ap.add_argument(
        "--strict",
        action="store_true",
        help="exit non-zero if any symbol has errors",
    )
    args = ap.parse_args(argv)

    reports = _validate_cache(args.interval, args.jump_threshold)
    if not reports:
        print(f"No cached *_{args.interval}.csv files found.", file=sys.stderr)
        return 0

    header = (
        f"{'symbol':22s} {'rows':>7s} {'ok':>4s} " f"{'err':>4s} {'warn':>5s} {'miss':>5s}  range"
    )
    print(header)
    print("-" * len(header))
    any_error = False
    for r in sorted(reports, key=lambda r: r.symbol or ""):
        any_error = any_error or not r.ok
        span = (
            f"{r.start:%Y-%m-%d}->{r.end:%Y-%m-%d}"
            if r.start is not None and r.end is not None
            else "-"
        )
        print(
            f"{(r.symbol or '?'):22s} {r.rows:7d} "
            f"{'yes' if r.ok else 'NO':>4s} {len(r.errors):4d} "
            f"{len(r.warnings):5d} {r.missing_bars:5d}  {span}"
        )
        for issue in r.errors:
            print(f"    ERROR  {issue.code}: {issue.message}")

    print(f"\nValidated at {datetime.now().astimezone().isoformat(timespec='seconds')}")
    if args.strict and any_error:
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
