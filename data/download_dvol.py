#!/usr/bin/env python3
"""
Download Deribit's DVOL implied-volatility index history (public, no API key).

DVOL is Deribit's 30-day forward-looking implied-volatility index for an asset —
the crypto analog of the equity VIX, derived from the full options surface. A
high DVOL means the options market is pricing elevated uncertainty (fear); a low
DVOL means complacency. It is a genuinely *different* information source from the
1h OHLCV bars: it is forward-looking and reflects options-market positioning, not
realised price.

Endpoint:  GET /api/v2/public/get_volatility_index_data
    currency=BTC|ETH, resolution in seconds (3600 = 1h), start/end in epoch-ms.
    Returns OHLC candles of the index: [ts_ms, open, high, low, close].

Only BTC and ETH have a DVOL index on Deribit (SOL options are not yet liquid
enough). History begins ~2021-04-01. We page forward in <=1000-candle windows.

Saves CSV: data/cache/<BASE>_dvol_<interval>.csv with columns
    [timestamp, dvol_open, dvol_high, dvol_low, dvol_close]
(timestamp = epoch-ms, matching the OHLCV cache convention).

Usage:  python3 data/download_dvol.py --currencies BTC ETH --interval 1h
On total failure it exits non-zero so callers can detect the offline case.
"""

from __future__ import annotations
import argparse
import csv
import sys
import time
import json
import urllib.request
import urllib.error
from datetime import datetime, timezone
from pathlib import Path

from data.atomic_io import atomic_write

URL = "https://www.deribit.com/api/v2/public/get_volatility_index_data"
CACHE = Path(__file__).parent / "cache"
_UA = {"User-Agent": "Mozilla/5.0", "Accept": "application/json"}
_RES = {"1h": 3600, "4h": 14400, "1d": 86400}
# Deribit caps a single response at ~1000 candles; page in windows under that.
_PAGE_CANDLES = 900


def _fetch(currency: str, res_s: int, start_ms: int, end_ms: int) -> list[list]:
    url = (
        f"{URL}?currency={currency}&resolution={res_s}"
        f"&start_timestamp={start_ms}&end_timestamp={end_ms}"
    )
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers=_UA)
            with urllib.request.urlopen(req, timeout=30) as r:
                payload = json.loads(r.read().decode())
            return payload.get("result", {}).get("data", []) or []
        except (urllib.error.URLError, TimeoutError) as e:
            wait = 2**attempt
            print(f"  retry {attempt+1}/5 after {wait}s ({e})", file=sys.stderr)
            time.sleep(wait)
    raise RuntimeError(f"failed to fetch DVOL {currency} @ {start_ms}")


def download(currency: str, interval: str, start_ms: int, out_dir: Path) -> int:
    res_s = _RES[interval]
    step_ms = res_s * 1000
    window_ms = _PAGE_CANDLES * step_ms
    now_ms = int(time.time() * 1000)
    rows: dict[int, list] = {}
    cursor = start_ms
    while cursor < now_ms:
        end = min(cursor + window_ms, now_ms)
        page = _fetch(currency, res_s, cursor, end)
        for c in page:
            rows[int(c[0])] = c  # [ts, o, h, l, c]
        cursor = end + step_ms
        time.sleep(0.2)  # be polite

    if not rows:
        return 0
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{currency}_dvol_{interval}.csv"
    with atomic_write(out, mode="w") as f:
        w = csv.writer(f)
        w.writerow(["timestamp", "dvol_open", "dvol_high", "dvol_low", "dvol_close"])
        for ts in sorted(rows):
            c = rows[ts]
            w.writerow([ts, c[1], c[2], c[3], c[4]])
    span0 = datetime.fromtimestamp(min(rows) / 1000, timezone.utc)
    span1 = datetime.fromtimestamp(max(rows) / 1000, timezone.utc)
    print(
        f"{currency} DVOL → {out.name}: {len(rows)} candles "
        f"({span0:%Y-%m-%d} → {span1:%Y-%m-%d})"
    )
    return len(rows)


def load_dvol_csv(currency: str, interval: str = "1h"):
    """Load a saved DVOL CSV → DataFrame indexed by UTC timestamp with the
    dvol_* columns. ``dvol_close`` is the index level (annualised vol, in %)."""
    import pandas as pd

    path = CACHE / f"{currency}_dvol_{interval}.csv"
    df = pd.read_csv(path)
    idx = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df = df.drop(columns=["timestamp"]).set_index(idx)
    df.index.name = "timestamp"
    return df.sort_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--currencies", nargs="+", default=["BTC", "ETH"])
    ap.add_argument("--interval", default="1h", choices=list(_RES))
    ap.add_argument("--start", default="2021-04-01")
    ap.add_argument("--out", default=str(CACHE))
    args = ap.parse_args()

    start_ms = int(
        datetime.strptime(args.start, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp() * 1000
    )
    out_dir = Path(args.out)
    total = 0
    for cur in args.currencies:
        try:
            total += download(cur, args.interval, start_ms, out_dir)
        except Exception as e:
            print(f"{cur}: FAILED -- {e}", file=sys.stderr)
    if total == 0:
        print("No DVOL data downloaded (offline?).", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
