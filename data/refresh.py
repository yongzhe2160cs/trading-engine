#!/usr/bin/env python3
"""End-to-end cache refresh: backfill -> manifest -> quality gate.

Ties the data-pipeline pieces into one command so an operator (or a cron job, or
CI) can keep the cache current and trustworthy with a single call:

1. **Backfill** — incrementally update each symbol's OHLCV CSV from the exchange
   (resume from the last cached bar; see :mod:`data.backfill`).
2. **Manifest** — rebuild ``data/cache/manifest.json`` (rows, span, content hash,
   per-dataset quality rollup; see :mod:`data.manifest`).
3. **Quality gate** — validate every refreshed OHLCV frame
   (:func:`data.quality.validate_ohlcv`) and, when available, the auxiliary
   non-OHLCV series (:mod:`data.aux_quality`, optional import).

``--check`` runs steps 2–3 *without* fetching and additionally flags datasets
whose newest bar is older than ``--max-age-hours`` — a cheap freshness assertion
suitable for CI. It exits non-zero if any dataset has quality errors or is stale.

The exchange call is injected (``fetch_page``) so the orchestration is unit-
testable with no network; the CLI wires in the real
``data.download_binance._fetch_page``.

CLI::

    python -m data.refresh --symbols BTCUSDT ETHUSDT SOLUSDT
    python -m data.refresh --check --max-age-hours 36
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from data import backfill, manifest, quality

CACHE_DIR = Path(__file__).resolve().parent / "cache"


@dataclass
class RefreshResult:
    """Outcome of a refresh/check run."""

    updated: dict[str, int] = field(default_factory=dict)  # label -> bars added
    manifest_path: str | None = None
    n_datasets: int = 0
    n_unhealthy: int = 0
    quality_errors: dict[str, list[str]] = field(default_factory=dict)
    stale: list[str] = field(default_factory=list)
    aux_errors: dict[str, list[str]] = field(default_factory=dict)
    parquet_converted: int = 0

    @property
    def ok(self) -> bool:
        return not self.quality_errors and not self.stale and not self.aux_errors

    def to_dict(self) -> dict:
        return {
            "updated": self.updated,
            "manifest_path": self.manifest_path,
            "n_datasets": self.n_datasets,
            "n_unhealthy": self.n_unhealthy,
            "quality_errors": self.quality_errors,
            "stale": self.stale,
            "aux_errors": self.aux_errors,
            "parquet_converted": self.parquet_converted,
            "ok": self.ok,
        }


def _quality_scan(cache_dir: Path, interval: str) -> dict[str, list[str]]:
    """Validate every cached OHLCV frame; return ``{symbol: [error codes]}``."""
    from data import csv_loader

    errors: dict[str, list[str]] = {}
    for path in sorted(cache_dir.glob(f"*_{interval}.csv")):
        symbol = path.name[: -len(f"_{interval}.csv")]
        try:
            df = csv_loader.load_ohlcv_csv(path)
        except (ValueError, KeyError):
            # Non-OHLCV sibling sharing the *_1h.csv suffix (e.g. DVOL) — the
            # aux scan covers those.
            continue
        report = quality.validate_ohlcv(df, interval=interval, symbol=symbol)
        if not report.ok:
            errors[symbol] = [i.code for i in report.errors]
    return errors


def _aux_scan(cache_dir: Path) -> dict[str, list[str]]:
    """Validate auxiliary series if data.aux_quality is available (optional)."""
    try:
        from data import aux_quality
    except ImportError:
        return {}
    errors: dict[str, list[str]] = {}
    for report in aux_quality._validate_known(cache_dir):
        if not report.ok:
            errors[report.name] = [i.code for i in report.errors]
    return errors


def refresh(
    symbols: list[str],
    *,
    fetch_page=None,
    interval: str = "1h",
    cache_dir: Path | str = CACHE_DIR,
    default_start_ms: int | None = None,
    now_ms: int | None = None,
    do_backfill: bool = True,
    max_age_hours: float | None = None,
    ref_now: str | None = None,
    parquet: bool = False,
) -> RefreshResult:
    """Run the refresh pipeline and return a :class:`RefreshResult`.

    With ``do_backfill`` True, each symbol is incrementally updated via
    ``fetch_page`` (required in that mode). With it False (the ``--check`` path)
    no fetching happens — only manifest rebuild + quality/aux scan + staleness.

    When ``parquet`` is True, every cached ``*_{interval}.csv`` is (re)written as
    parquet via :func:`data.store.convert_all` after the manifest/quality steps,
    so the faster columnar copy stays in lock-step with the refreshed CSVs.
    """
    cache_dir = Path(cache_dir)
    result = RefreshResult()

    if do_backfill:
        if fetch_page is None:
            raise ValueError("do_backfill=True requires a fetch_page callable")
        if default_start_ms is None:
            default_start_ms = backfill._to_ms("2021-01-01")
        for label in symbols:
            r = backfill.update_symbol(
                label,
                interval,
                fetch_page,
                cache_dir=cache_dir,
                default_start_ms=default_start_ms,
                now_ms=now_ms,
            )
            result.updated[label] = r["added"]

    m = manifest.build_manifest(cache_dir, interval=interval)
    path = manifest.write_manifest(m, cache_dir)
    result.manifest_path = str(path)
    result.n_datasets = m["n_datasets"]
    result.n_unhealthy = m["n_unhealthy"]

    result.quality_errors = _quality_scan(cache_dir, interval)
    result.aux_errors = _aux_scan(cache_dir)

    if max_age_hours is not None:
        stale = manifest.stale_datasets(m, max_age_hours, now=ref_now)
        result.stale = [d["symbol"] for d in stale]

    if parquet:
        from data.store import convert_all

        result.parquet_converted = len(convert_all(interval, cache_dir=cache_dir, overwrite=True))

    return result


def _resolve_labels(symbols: list[str]) -> list[str]:
    """Map spot symbols (BTCUSDT) to on-disk labels (BTC_USDT_USDT)."""
    from data.download_binance import PERP_LABEL

    return [PERP_LABEL.get(s, s) for s in symbols]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Refresh + validate the data cache.")
    ap.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT", "SOLUSDT"])
    ap.add_argument("--interval", default="1h")
    ap.add_argument("--start", default="2021-01-01")
    ap.add_argument("--cache-dir", default=str(CACHE_DIR))
    ap.add_argument(
        "--check",
        action="store_true",
        help="don't fetch; rebuild manifest + validate + freshness only",
    )
    ap.add_argument(
        "--max-age-hours",
        type=float,
        default=None,
        help="flag (and, with --check, fail on) datasets whose newest bar is older",
    )
    ap.add_argument(
        "--parquet",
        action="store_true",
        help="after refreshing, (re)write each cached CSV as parquet",
    )
    args = ap.parse_args(argv)

    cache_dir = Path(args.cache_dir)
    labels = _resolve_labels(args.symbols)

    fetch_page = None
    if not args.check:
        from data.download_binance import _fetch_page

        fetch_page = _fetch_page

    result = refresh(
        labels,
        fetch_page=fetch_page,
        interval=args.interval,
        cache_dir=cache_dir,
        default_start_ms=backfill._to_ms(args.start),
        do_backfill=not args.check,
        max_age_hours=args.max_age_hours,
        parquet=args.parquet,
    )

    if result.updated:
        for label, added in result.updated.items():
            print(f"{label:18s} +{added} new bar(s)")
    print(
        f"manifest: {result.n_datasets} dataset(s), "
        f"{result.n_unhealthy} unhealthy -> {result.manifest_path}"
    )
    for sym, codes in result.quality_errors.items():
        print(f"  QUALITY FAIL {sym}: {', '.join(codes)}", file=sys.stderr)
    for name, codes in result.aux_errors.items():
        print(f"  AUX FAIL {name}: {', '.join(codes)}", file=sys.stderr)
    for sym in result.stale:
        print(f"  STALE {sym}", file=sys.stderr)
    if result.parquet_converted:
        print(f"parquet: converted {result.parquet_converted} file(s)")
    print(f"refreshed at {datetime.now(timezone.utc).isoformat(timespec='seconds')}")

    # In --check mode, quality errors / staleness are fatal (CI gate).
    if args.check and not result.ok:
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
