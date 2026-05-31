#!/usr/bin/env python3
"""
Multi-year perpetual funding-rate history from Binance Vision (public, no key).

The OKX endpoint (data/download_funding.py) only retains ~3 months of funding
history — far too short for a multi-year significance test. Binance publishes
*monthly* funding-rate dumps on its public data mirror (data.binance.vision),
keyless, back to each contract's inception (BTC/ETH from 2020, SOL from 2021).
These reach the contract's full life, which is what a TSMOM-sentiment study needs.

Each monthly ZIP holds a CSV:  calc_time, funding_interval_hours, last_funding_rate
  - calc_time            : settlement timestamp (epoch-ms)
  - last_funding_rate    : the funding rate settled that interval (e.g. 0.0001 = 1bp)
Funding settles every 8h (00:00/08:00/16:00 UTC); the rate is signed — POSITIVE
means longs pay shorts (crowded-long / bullish positioning), negative the reverse.

We list the available months via the S3 bucket listing, download each ZIP, and
concatenate into one CSV per symbol:
    data/cache/<BASE>_USDT_funding_full.csv  with [timestamp, funding_rate]
matching data/download_funding.load_funding_csv's shape (so it is a drop-in,
longer-history replacement).

Usage:  python3 data/download_funding_history.py --symbols BTC ETH SOL
Exits non-zero if nothing downloaded (offline).
"""

from __future__ import annotations
import argparse
import csv
import io
import re
import sys
import time
import urllib.request
import urllib.error
import zipfile
from pathlib import Path

from data.atomic_io import atomic_write

BUCKET = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
DL = "https://data.binance.vision"
CACHE = Path(__file__).parent / "cache"
_UA = {"User-Agent": "Mozilla/5.0"}


def _get(url: str, timeout: int = 40) -> bytes:
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers=_UA)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except (urllib.error.URLError, TimeoutError) as e:
            wait = 2**attempt
            print(f"  retry {attempt+1}/5 after {wait}s ({e})", file=sys.stderr)
            time.sleep(wait)
    raise RuntimeError(f"failed to GET {url}")


def list_months(pair: str) -> list[str]:
    """Return the YYYY-MM month tags with a funding dump for ``pair`` (e.g.
    BTCUSDT), via the public S3 bucket listing."""
    prefix = f"data/futures/um/monthly/fundingRate/{pair}/"
    body = _get(f"{BUCKET}?delimiter=/&prefix={prefix}").decode()
    keys = re.findall(r"<Key>([^<]+)</Key>", body)
    months = []
    for k in keys:
        m = re.search(rf"{pair}-fundingRate-(\d{{4}}-\d{{2}})\.zip$", k)
        if m:
            months.append(m.group(1))
    return sorted(set(months))


def _parse_zip(blob: bytes) -> list[tuple[int, float]]:
    """Extract (timestamp_ms, rate) rows from a monthly funding ZIP."""
    rows: list[tuple[int, float]] = []
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        name = z.namelist()[0]
        text = z.read(name).decode().splitlines()
    for line in text:
        parts = line.split(",")
        if len(parts) < 3 or not parts[0].strip().lstrip("-").isdigit():
            continue  # header or malformed
        rows.append((int(parts[0]), float(parts[2])))
    return rows


def download_symbol(base: str) -> int:
    pair = f"{base}USDT"
    months = list_months(pair)
    if not months:
        print(f"{base}: no monthly dumps listed", file=sys.stderr)
        return 0
    rows: dict[int, float] = {}
    for ym in months:
        url = f"{DL}/data/futures/um/monthly/fundingRate/{pair}/{pair}-fundingRate-{ym}.zip"
        try:
            for ts, rate in _parse_zip(_get(url)):
                rows[ts] = rate
        except Exception as e:
            print(f"  {base} {ym}: skip ({e})", file=sys.stderr)
        time.sleep(0.1)
    if not rows:
        return 0
    CACHE.mkdir(parents=True, exist_ok=True)
    out = CACHE / f"{base}_USDT_funding_full.csv"
    with atomic_write(out, mode="w") as f:
        w = csv.writer(f)
        w.writerow(["timestamp", "funding_rate"])
        for ts in sorted(rows):
            w.writerow([ts, rows[ts]])
    from datetime import datetime, timezone

    s0 = datetime.fromtimestamp(min(rows) / 1000, timezone.utc)
    s1 = datetime.fromtimestamp(max(rows) / 1000, timezone.utc)
    print(
        f"{base}: wrote {len(rows)} funding rows -> {out.name} " f"({s0:%Y-%m-%d} → {s1:%Y-%m-%d})"
    )
    return len(rows)


def load_funding_full(base: str):
    """Load the full-history funding CSV → pd.Series(signed per-interval rate,
    UTC index). POSITIVE = longs pay (crowded long)."""
    import pandas as pd

    path = CACHE / f"{base}_USDT_funding_full.csv"
    df = pd.read_csv(path)
    idx = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    return pd.Series(
        df["funding_rate"].astype(float).values, index=idx, name="funding_rate"
    ).sort_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", nargs="+", default=["BTC", "ETH", "SOL"])
    args = ap.parse_args()
    total = 0
    for base in args.symbols:
        try:
            total += download_symbol(base)
        except Exception as e:
            print(f"{base}: FAILED -- {e}", file=sys.stderr)
    if total == 0:
        print("No funding data downloaded (offline?).", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
