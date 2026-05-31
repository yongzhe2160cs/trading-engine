#!/usr/bin/env python3
"""Quality validation for the *auxiliary* (non-OHLCV) cached time-series.

``data.quality`` validates OHLCV frames. But the cache also holds a handful of
single-value-per-row series that feed signals and dashboards and currently have
**no** quality checks at all:

* ``{SYM}_USDT_funding_full.csv`` — ``timestamp, funding_rate``
* ``{sym}_onchain.csv`` — ``timestamp, mvrv, flow_in, flow_out, net_flow, ...``
* ``btc_dominance.csv``, ``feargreed.csv``, ``gtrends.csv`` — ``timestamp, <value>``

This module is a generic validator for that shape: an epoch/ISO ``timestamp``
column plus one or more numeric value columns. It checks the timestamp axis
(parseable, sorted, unique), value integrity (NaN, optional per-column bounds)
and continuity (gap detection at an optional fixed cadence). Like
:mod:`data.quality` it returns a structured report rather than raising, so the
caller decides what is fatal.

CLI::

    python -m data.aux_quality                    # validate the known aux files
    python -m data.aux_quality --strict           # non-zero exit on any error
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

CACHE_DIR = Path(__file__).resolve().parent / "cache"

# Accepted timestamp column names (lower-cased on lookup), matching csv_loader.
_TS_ALIASES = ("timestamp", "time", "date", "datetime", "ts", "unix")


@dataclass(frozen=True)
class AuxIssue:
    code: str
    severity: str  # "error" | "warning"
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
class AuxReport:
    name: str
    rows: int
    columns: list[str]
    start: pd.Timestamp | None
    end: pd.Timestamp | None
    issues: list[AuxIssue] = field(default_factory=list)

    @property
    def errors(self) -> list[AuxIssue]:
        return [i for i in self.issues if i.severity == "error"]

    @property
    def warnings(self) -> list[AuxIssue]:
        return [i for i in self.issues if i.severity == "warning"]

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "rows": self.rows,
            "columns": self.columns,
            "start": self.start.isoformat() if self.start is not None else None,
            "end": self.end.isoformat() if self.end is not None else None,
            "ok": self.ok,
            "n_errors": len(self.errors),
            "n_warnings": len(self.warnings),
            "issues": [i.to_dict() for i in self.issues],
        }


def _parse_timestamp(s: pd.Series) -> pd.Series:
    """Parse an epoch (ms/s) or ISO timestamp column to UTC, like csv_loader."""
    if pd.api.types.is_numeric_dtype(s):
        v = s.astype("int64")
        med = v.abs().median()
        if med > 1e17:
            unit = "ns"
        elif med > 1e14:
            unit = "us"
        elif med > 1e11:
            unit = "ms"
        else:
            unit = "s"
        return pd.to_datetime(v, unit=unit, utc=True, errors="coerce")
    # errors="coerce": unparseable strings become NaT, surfaced by the
    # timestamp_nan check rather than crashing the validator.
    return pd.to_datetime(s, utc=True, errors="coerce")


def validate_aux_frame(
    df: pd.DataFrame,
    *,
    name: str = "<frame>",
    value_columns: list[str] | None = None,
    bounds: dict[str, tuple[float | None, float | None]] | None = None,
    expected_freq: str | None = None,
) -> AuxReport:
    """Validate one auxiliary time-series frame.

    Parameters
    ----------
    df:
        Raw frame with a timestamp column (any of ``_TS_ALIASES``) plus value
        columns.
    value_columns:
        Which columns must be present and numeric. Defaults to every non-
        timestamp column found.
    bounds:
        Optional ``{column: (lo, hi)}`` inclusive sanity bounds; values outside
        are an error. ``None`` on either side disables that side.
    expected_freq:
        Optional pandas offset (e.g. ``"1h"``, ``"8h"``, ``"1D"``) — when given,
        spacing larger than one step is flagged as a missing-bar warning.
    """
    issues: list[AuxIssue] = []
    cols_lower = {str(c).strip().lower(): c for c in df.columns}

    ts_key = next((a for a in _TS_ALIASES if a in cols_lower), None)
    if ts_key is None:
        issues.append(
            AuxIssue(
                "no_timestamp",
                "error",
                f"no timestamp column (looked for {list(_TS_ALIASES)})",
            )
        )
        return AuxReport(name, len(df), list(df.columns), None, None, issues)

    ts_col = cols_lower[ts_key]
    try:
        ts = _parse_timestamp(df[ts_col])
    except (ValueError, TypeError, OverflowError) as e:
        issues.append(AuxIssue("bad_timestamp", "error", f"unparseable timestamps: {e}"))
        return AuxReport(name, len(df), list(df.columns), None, None, issues)

    n_ts_nan = int(ts.isna().sum())
    if n_ts_nan:
        issues.append(AuxIssue("timestamp_nan", "error", f"{n_ts_nan} NaT timestamp(s)", n_ts_nan))

    if not ts.is_monotonic_increasing:
        issues.append(AuxIssue("timestamp_unsorted", "error", "timestamps not ascending"))

    n_dupes = int(ts.duplicated().sum())
    if n_dupes:
        issues.append(
            AuxIssue("timestamp_duplicate", "error", f"{n_dupes} duplicate timestamp(s)", n_dupes)
        )

    present_values = [c for c in df.columns if c != ts_col]
    if value_columns is None:
        value_columns = present_values
    else:
        missing = [c for c in value_columns if c not in df.columns]
        if missing:
            issues.append(
                AuxIssue(
                    "missing_columns",
                    "error",
                    f"missing value column(s): {missing}",
                    len(missing),
                )
            )
        value_columns = [c for c in value_columns if c in df.columns]

    for col in value_columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            issues.append(AuxIssue("non_numeric", "error", f"column {col!r} is non-numeric"))
            continue
        n_nan = int(df[col].isna().sum())
        if n_nan:
            issues.append(AuxIssue("nan_values", "error", f"{n_nan} NaN in {col!r}", n_nan))
        if bounds and col in bounds:
            lo, hi = bounds[col]
            series = df[col]
            n_out = 0
            if lo is not None:
                n_out += int((series < lo).sum())
            if hi is not None:
                n_out += int((series > hi).sum())
            if n_out:
                issues.append(
                    AuxIssue(
                        "out_of_bounds",
                        "error",
                        f"{n_out} value(s) of {col!r} outside [{lo}, {hi}]",
                        n_out,
                    )
                )

    # Continuity (warning): only meaningful with a sorted, unique, NaT-free axis.
    if expected_freq is not None and not n_ts_nan and not n_dupes and ts.is_monotonic_increasing:
        # pd.Timedelta parses "1h"/"8h"/"1D" directly; going via to_offset()
        # raises on non-fixed offsets like Day under pandas 3.
        step = pd.Timedelta(expected_freq)
        deltas = ts.diff().dropna()
        missing = int(((deltas[deltas > step] / step) - 1).round().sum())
        if missing > 0:
            issues.append(
                AuxIssue(
                    "missing_bars",
                    "warning",
                    f"{missing} missing bar(s) vs {expected_freq}",
                    missing,
                )
            )

    valid_ts = ts.dropna()
    return AuxReport(
        name=name,
        rows=len(df),
        columns=list(df.columns),
        start=valid_ts.min() if len(valid_ts) else None,
        end=valid_ts.max() if len(valid_ts) else None,
        issues=issues,
    )


# Known cache files and their sensible bounds / cadence. Globs expand the
# per-symbol families so new symbols are picked up automatically.
KNOWN_AUX_SPECS: tuple[dict, ...] = (
    {
        "glob": "*_funding_full.csv",
        "value_columns": ["funding_rate"],
        # 8h funding is rarely beyond +/-3% per period; flag clearly-broken values.
        "bounds": {"funding_rate": (-0.05, 0.05)},
        "expected_freq": "8h",
    },
    {
        "glob": "*_onchain.csv",
        "value_columns": ["mvrv"],
        "bounds": {"mvrv": (0.0, None)},
        "expected_freq": "1D",
    },
    {"glob": "btc_dominance.csv", "expected_freq": None},
    {"glob": "feargreed.csv", "expected_freq": None},
    {"glob": "gtrends.csv", "expected_freq": None},
)


def _validate_known(cache_dir: Path) -> list[AuxReport]:
    reports: list[AuxReport] = []
    for spec in KNOWN_AUX_SPECS:
        for path in sorted(cache_dir.glob(spec["glob"])):
            df = pd.read_csv(path)
            reports.append(
                validate_aux_frame(
                    df,
                    name=path.name,
                    value_columns=spec.get("value_columns"),
                    bounds=spec.get("bounds"),
                    expected_freq=spec.get("expected_freq"),
                )
            )
    return reports


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Validate auxiliary (non-OHLCV) cached series.")
    ap.add_argument("--cache-dir", default=str(CACHE_DIR))
    ap.add_argument("--strict", action="store_true", help="exit non-zero on any error")
    args = ap.parse_args(argv)

    reports = _validate_known(Path(args.cache_dir))
    if not reports:
        print("No known auxiliary files found.", file=sys.stderr)
        return 0

    header = f"{'file':28s} {'rows':>7s} {'ok':>4s} {'err':>4s} {'warn':>5s}  range"
    print(header)
    print("-" * len(header))
    any_error = False
    for r in reports:
        any_error = any_error or not r.ok
        span = (
            f"{r.start:%Y-%m-%d}->{r.end:%Y-%m-%d}"
            if r.start is not None and r.end is not None
            else "-"
        )
        print(
            f"{r.name:28s} {r.rows:7d} {'yes' if r.ok else 'NO':>4s} "
            f"{len(r.errors):4d} {len(r.warnings):5d}  {span}"
        )
        for issue in r.errors:
            print(f"    ERROR  {issue.code}: {issue.message}")

    if args.strict and any_error:
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
