#!/usr/bin/env python3
"""
Downloader for historical perpetual-swap funding rates (public, no API key).

Primary source: OKX  GET /api/v5/public/funding-rate-history
    instId=BTC-USDT-SWAP, limit=100, after=<ms> pages BACKWARD (older than ts).
We persist the *realizedRate* (the rate actually settled & paid/received), which
is what a funding-harvest book collects — falling back to fundingRate if absent.

(Bybit and Binance funding endpoints return 403/451 from many datacenter IPs;
OKX is reachable and its USDT-SWAP funding is economically equivalent for a
delta-neutral carry study. The strategy code is venue-agnostic.)

Saves CSV: data/cache/<BASE>_USDT_funding.csv with columns
[timestamp, funding_rate] (per-interval rate, e.g. 0.0001 = 1bp/interval).

Usage: python3 data/download_funding.py --symbols BTC ETH SOL
On total failure it exits non-zero so callers can detect the offline case.
"""
from __future__ import annotations
import argparse
import csv
import math
import re
import sys
import time
import urllib.request
import json
from pathlib import Path

OKX_URL = "https://www.okx.com/api/v5/public/funding-rate-history"
CACHE = Path(__file__).parent / "cache"
_UA = {"User-Agent": "Mozilla/5.0", "Accept": "application/json"}
MAX_PAGES = 1000
MAX_PAUSE_SECONDS = 10.0


def _page_count(value):
    if isinstance(value, bool):
        raise ValueError(f"pages must be between 1 and {MAX_PAGES}")
    try:
        normalized = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"pages must be between 1 and {MAX_PAGES}") from exc
    if not 1 <= normalized <= MAX_PAGES:
        raise ValueError(f"pages must be between 1 and {MAX_PAGES}")
    return normalized


def _fetch(inst_id: str, after_ms: int | None, limit: int = 100) -> list[dict]:
    url = f"{OKX_URL}?instId={inst_id}&limit={limit}"
    if after_ms is not None:
        url += f"&after={after_ms}"
    req = urllib.request.Request(url, headers=_UA)
    with urllib.request.urlopen(req, timeout=20) as r:
        payload = json.loads(r.read().decode())
    if payload.get("code") not in ("0", 0):
        raise RuntimeError(f"OKX error: {payload.get('msg')} ({payload.get('code')})")
    return payload["data"]


def download_symbol(base: str, pages: int = 120, pause: float = 0.15) -> int:
    """Page backward through funding history, oldest→newest, to CSV."""
    if not isinstance(base, str) or not re.fullmatch(r"[A-Z0-9]{1,20}", base):
        raise ValueError("base must contain 1-20 uppercase letters or digits")
    pages = _page_count(pages)
    if isinstance(pause, bool):
        raise ValueError(f"pause must be between 0 and {MAX_PAUSE_SECONDS}")
    try:
        pause = float(pause)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"pause must be between 0 and {MAX_PAUSE_SECONDS}") from exc
    if not math.isfinite(pause) or not 0 <= pause <= MAX_PAUSE_SECONDS:
        raise ValueError(f"pause must be between 0 and {MAX_PAUSE_SECONDS}")

    inst_id = f"{base}-USDT-SWAP"
    rows: dict[int, float] = {}
    after: int | None = None
    for _ in range(pages):
        batch = _fetch(inst_id, after)
        if not batch:
            break
        if not isinstance(batch, list) or not all(isinstance(it, dict) for it in batch):
            raise ValueError("OKX payload must contain a list of funding rows")
        for it in batch:
            try:
                ts = int(it["fundingTime"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError("OKX payload contains an invalid funding timestamp") from exc
            rate = it.get("realizedRate") or it.get("fundingRate")
            if rate not in (None, ""):
                try:
                    normalized_rate = float(rate)
                except (TypeError, ValueError) as exc:
                    raise ValueError("OKX payload contains an invalid funding rate") from exc
                if not math.isfinite(normalized_rate):
                    raise ValueError("OKX payload contains an invalid funding rate")
                rows[ts] = normalized_rate
        next_after = min(int(it["fundingTime"]) for it in batch)  # next page = older
        if after is not None and next_after >= after:
            raise ValueError("OKX funding pagination did not advance")
        after = next_after
        time.sleep(pause)
    if not rows:
        return 0
    CACHE.mkdir(parents=True, exist_ok=True)
    out = CACHE / f"{base}_USDT_funding.csv"
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["timestamp", "funding_rate"])
        for ts in sorted(rows):
            w.writerow([ts, rows[ts]])
    print(f"{base}: wrote {len(rows)} funding rows -> {out}")
    return len(rows)


def load_funding_csv(base: str):
    """Load a saved funding CSV -> pd.Series(per-interval rate, UTC index)."""
    import pandas as pd
    path = CACHE / f"{base}_USDT_funding.csv"
    df = pd.read_csv(path)
    idx = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    return pd.Series(df["funding_rate"].astype(float).values, index=idx, name="funding_rate")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", nargs="+", default=["BTC", "ETH", "SOL"])
    ap.add_argument("--pages", type=_page_count, default=120)
    args = ap.parse_args()
    total = 0
    for base in args.symbols:
        try:
            total += download_symbol(base, pages=args.pages)
        except Exception as e:  # network / API failure -> report, keep going
            print(f"{base}: FAILED -- {e}", file=sys.stderr)
    if total == 0:
        print("No funding data downloaded (offline?).", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
