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
import math
import re
import sys
import time
import urllib.request
import urllib.error
import zipfile
from pathlib import Path

BUCKET = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
DL = "https://data.binance.vision"
CACHE = Path(__file__).parent / "cache"
_UA = {"User-Agent": "Mozilla/5.0"}
MAX_DOWNLOAD_BYTES = 25_000_000
MAX_UNCOMPRESSED_BYTES = 10_000_000
MAX_MONTHS = 240
MAX_ARCHIVE_ROWS = 10_000


def _get(url: str, timeout: int = 40) -> bytes:
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers=_UA)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                body = r.read(MAX_DOWNLOAD_BYTES + 1)
                if len(body) > MAX_DOWNLOAD_BYTES:
                    raise ValueError(f"download exceeded {MAX_DOWNLOAD_BYTES} bytes")
                return body
        except (urllib.error.URLError, TimeoutError) as e:
            wait = 2 ** attempt
            print(f"  retry {attempt+1}/5 after {wait}s ({e})", file=sys.stderr)
            time.sleep(wait)
    raise RuntimeError(f"failed to GET {url}")


def list_months(pair: str) -> list[str]:
    """Return the YYYY-MM month tags with a funding dump for ``pair`` (e.g.
    BTCUSDT), via the public S3 bucket listing."""
    if not isinstance(pair, str) or not re.fullmatch(r"[A-Z0-9]{1,20}", pair):
        raise ValueError("pair must contain 1-20 uppercase letters or digits")
    prefix = f"data/futures/um/monthly/fundingRate/{pair}/"
    body = _get(f"{BUCKET}?delimiter=/&prefix={prefix}").decode()
    keys = re.findall(r"<Key>([^<]+)</Key>", body)
    months = []
    for k in keys:
        m = re.search(rf"{pair}-fundingRate-(\d{{4}}-\d{{2}})\.zip$", k)
        if m:
            months.append(m.group(1))
    months = sorted(set(months))
    if len(months) > MAX_MONTHS:
        raise ValueError(f"funding archive listing exceeded {MAX_MONTHS} months")
    return months


def _parse_zip(blob: bytes) -> list[tuple[int, float]]:
    """Extract (timestamp_ms, rate) rows from a monthly funding ZIP."""
    if not isinstance(blob, bytes) or len(blob) > MAX_DOWNLOAD_BYTES:
        raise ValueError("funding archive has an invalid compressed size")
    rows: list[tuple[int, float]] = []
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        files = [info for info in z.infolist() if not info.is_dir()]
        if len(files) != 1 or files[0].file_size > MAX_UNCOMPRESSED_BYTES:
            raise ValueError("funding archive must contain one bounded CSV file")
        name = files[0].filename
        if not name.lower().endswith(".csv"):
            raise ValueError("funding archive must contain a CSV file")
        text = z.read(name).decode().splitlines()
    for line in text:
        parts = line.split(",")
        if len(parts) < 3 or not parts[0].strip().lstrip("-").isdigit():
            continue  # header or malformed
        timestamp = int(parts[0])
        try:
            rate = float(parts[2])
        except ValueError as exc:
            raise ValueError("funding archive contains an invalid rate") from exc
        if timestamp < 0 or not math.isfinite(rate):
            raise ValueError("funding archive contains an invalid row")
        rows.append((timestamp, rate))
        if len(rows) > MAX_ARCHIVE_ROWS:
            raise ValueError(f"funding archive exceeded {MAX_ARCHIVE_ROWS} rows")
    return rows


def download_symbol(base: str) -> int:
    if not isinstance(base, str) or not re.fullmatch(r"[A-Z0-9]{1,10}", base):
        raise ValueError("base must contain 1-10 uppercase letters or digits")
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
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["timestamp", "funding_rate"])
        for ts in sorted(rows):
            w.writerow([ts, rows[ts]])
    from datetime import datetime, timezone
    s0 = datetime.fromtimestamp(min(rows) / 1000, timezone.utc)
    s1 = datetime.fromtimestamp(max(rows) / 1000, timezone.utc)
    print(f"{base}: wrote {len(rows)} funding rows -> {out.name} "
          f"({s0:%Y-%m-%d} → {s1:%Y-%m-%d})")
    return len(rows)


def load_funding_full(base: str):
    """Load the full-history funding CSV → pd.Series(signed per-interval rate,
    UTC index). POSITIVE = longs pay (crowded long)."""
    import pandas as pd
    path = CACHE / f"{base}_USDT_funding_full.csv"
    df = pd.read_csv(path)
    idx = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    return pd.Series(df["funding_rate"].astype(float).values, index=idx,
                     name="funding_rate").sort_index()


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
