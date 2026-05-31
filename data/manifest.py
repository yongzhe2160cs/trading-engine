#!/usr/bin/env python3
"""A versioned manifest of the cached datasets.

The manifest is a single ``data/cache/manifest.json`` that records, for every
cached OHLCV file, *what* it contains (rows, first/last timestamp), *how fresh*
it is (file mtime + a content hash so a re-download with identical bytes is a
no-op), and *whether it is healthy* (a rolled-up quality summary from
:mod:`data.quality`). It is the cheap thing a human or a CI check reads to answer
"is our data complete and current?" without re-loading every multi-MB CSV.

CLI::

    python -m data.manifest                 # rebuild + write manifest.json
    python -m data.manifest --check         # verify on-disk manifest is current
    python -m data.manifest --max-age-hours 36   # warn if newest bar older
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from data import quality

CACHE_DIR = Path(__file__).resolve().parent / "cache"
MANIFEST_NAME = "manifest.json"
# Schema version for the manifest format itself, so a reader can detect a
# manifest written by an incompatible older/newer build.
MANIFEST_VERSION = 1


def _read_ohlcv(path: Path) -> pd.DataFrame:
    """Read a cached OHLCV file (``.csv`` or ``.parquet``) into canonical shape.

    Mirrors :func:`data.csv_loader.load_ohlcv`: UTC ``DatetimeIndex`` named
    ``timestamp`` and numeric OHLCV columns, sorted ascending.
    """
    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
        if quality.INDEX_NAME in df.columns:
            df = df.set_index(quality.INDEX_NAME)
    else:
        df = pd.read_csv(path)
        ts = df["timestamp"]
        if pd.api.types.is_numeric_dtype(ts):
            df["timestamp"] = pd.to_datetime(ts, unit="ms", utc=True)
        else:
            df["timestamp"] = pd.to_datetime(ts, utc=True)
        df = df.set_index("timestamp")
    df = df.sort_index()
    for col in quality.EXPECTED_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def _content_hash(path: Path) -> str:
    """SHA-256 of the file bytes, so identical re-downloads don't bump the hash."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _symbol_from_name(name: str, interval: str) -> str:
    """``BTC_USDT_USDT_1h.csv`` -> ``BTC_USDT_USDT`` for interval ``1h``."""
    stem = name.rsplit(".", 1)[0]
    return stem[: -len(f"_{interval}")] if stem.endswith(f"_{interval}") else stem


def build_entry(
    path: Path,
    *,
    interval: str = "1h",
    jump_threshold: float = quality.DEFAULT_JUMP_THRESHOLD,
    with_hash: bool = True,
) -> dict:
    """Build the manifest entry for a single cached file."""
    symbol = _symbol_from_name(path.name, interval)
    df = _read_ohlcv(path)
    report = quality.validate_ohlcv(
        df, interval=interval, symbol=symbol, jump_threshold=jump_threshold
    )
    stat = path.stat()
    entry = {
        "symbol": symbol,
        "interval": interval,
        "file": path.name,
        "format": path.suffix.lstrip("."),
        "rows": report.rows,
        "start": report.start.isoformat() if report.start is not None else None,
        "end": report.end.isoformat() if report.end is not None else None,
        "bytes": stat.st_size,
        "file_modified": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
        "quality": {
            "ok": report.ok,
            "n_errors": len(report.errors),
            "n_warnings": len(report.warnings),
            "missing_bars": report.missing_bars,
            "issues": [i.to_dict() for i in report.issues],
        },
    }
    if with_hash:
        entry["sha256"] = _content_hash(path)
    return entry


def build_manifest(
    cache_dir: Path | str = CACHE_DIR,
    *,
    interval: str = "1h",
    generated_at: str | None = None,
    jump_threshold: float = quality.DEFAULT_JUMP_THRESHOLD,
    with_hash: bool = True,
) -> dict:
    """Scan ``cache_dir`` for OHLCV files of ``interval`` and build the manifest.

    ``generated_at`` is injected (not read from the wall clock) so the result is
    deterministic and testable; it defaults to ``datetime.now(UTC)``.
    """
    cache_dir = Path(cache_dir)
    if generated_at is None:
        generated_at = datetime.now(timezone.utc).isoformat()

    paths: list[Path] = []
    for suffix in (".csv", ".parquet"):
        paths.extend(cache_dir.glob(f"*_{interval}{suffix}"))
    # A symbol may exist as both csv and parquet; prefer parquet, dedupe by symbol.
    by_symbol: dict[str, Path] = {}
    for p in sorted(paths):
        sym = _symbol_from_name(p.name, interval)
        if sym not in by_symbol or p.suffix == ".parquet":
            by_symbol[sym] = p

    datasets = [
        build_entry(
            by_symbol[sym],
            interval=interval,
            jump_threshold=jump_threshold,
            with_hash=with_hash,
        )
        for sym in sorted(by_symbol)
    ]
    return {
        "manifest_version": MANIFEST_VERSION,
        "interval": interval,
        "generated_at": generated_at,
        "n_datasets": len(datasets),
        "n_unhealthy": sum(1 for d in datasets if not d["quality"]["ok"]),
        "datasets": datasets,
    }


def write_manifest(manifest: dict, cache_dir: Path | str = CACHE_DIR) -> Path:
    """Write ``manifest`` as pretty JSON to ``cache_dir/manifest.json``."""
    path = Path(cache_dir) / MANIFEST_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=False) + "\n")
    return path


def load_manifest(cache_dir: Path | str = CACHE_DIR) -> dict:
    """Load the on-disk manifest; raises ``FileNotFoundError`` if absent."""
    path = Path(cache_dir) / MANIFEST_NAME
    if not path.exists():
        raise FileNotFoundError(f"No manifest at {path}. Run: python -m data.manifest")
    return json.loads(path.read_text())


def stale_datasets(manifest: dict, max_age_hours: float, *, now: str | None = None) -> list[dict]:
    """Return manifest entries whose newest bar is older than ``max_age_hours``.

    ``now`` (ISO string) is injectable for deterministic tests; defaults to the
    current UTC time.
    """
    ref = datetime.fromisoformat(now) if now is not None else datetime.now(timezone.utc)
    cutoff = pd.Timedelta(hours=max_age_hours)
    stale: list[dict] = []
    for d in manifest.get("datasets", []):
        if d.get("end") is None:
            stale.append(d)
            continue
        end = datetime.fromisoformat(d["end"])
        if ref - end > cutoff:
            stale.append(d)
    return stale


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build/check the data cache manifest.")
    ap.add_argument("--interval", default="1h")
    ap.add_argument("--cache-dir", default=str(CACHE_DIR))
    ap.add_argument(
        "--check",
        action="store_true",
        help="don't write; exit non-zero if on-disk manifest is missing/out-of-date",
    )
    ap.add_argument(
        "--max-age-hours",
        type=float,
        default=None,
        help="exit non-zero if any dataset's newest bar is older than this",
    )
    ap.add_argument(
        "--no-hash",
        action="store_true",
        help="skip the (slower) content hash",
    )
    args = ap.parse_args(argv)

    cache_dir = Path(args.cache_dir)
    fresh = build_manifest(cache_dir, interval=args.interval, with_hash=not args.no_hash)

    exit_code = 0
    if args.check:
        try:
            on_disk = load_manifest(cache_dir)
        except FileNotFoundError:
            print(
                "manifest.json is missing — run `python -m data.manifest`",
                file=sys.stderr,
            )
            return 1
        # Compare the substantive parts (ignore generated_at timestamp).
        fresh_cmp = {k: v for k, v in fresh.items() if k != "generated_at"}
        disk_cmp = {k: v for k, v in on_disk.items() if k != "generated_at"}
        if fresh_cmp != disk_cmp:
            print(
                "manifest.json is out of date — run `python -m data.manifest`",
                file=sys.stderr,
            )
            exit_code = 1
        else:
            print("manifest.json is up to date.")
    else:
        path = write_manifest(fresh, cache_dir)
        print(
            f"Wrote {path} ({fresh['n_datasets']} datasets, " f"{fresh['n_unhealthy']} unhealthy)."
        )

    if args.max_age_hours is not None:
        stale = stale_datasets(fresh, args.max_age_hours)
        if stale:
            for d in stale:
                print(f"STALE  {d['symbol']}: newest bar {d['end']}", file=sys.stderr)
            exit_code = exit_code or 1

    return exit_code


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
