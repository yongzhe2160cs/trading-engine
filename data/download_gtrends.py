#!/usr/bin/env python3
"""
Google Trends search-interest series via pytrends (public, no API key).

Hypothesis: retail attention leads/confirms price momentum — rising search volume
for "bitcoin"/"ethereum" should accompany positive momentum, while spikes in
"crypto crash" mark panic (a potential contrarian / fear signal).

Reality check baked in: Google Trends is **weekly** for any window longer than ~9
months (daily only for short windows) and is aggressively rate-limited (HTTP 429).
This downloader therefore:
  * pulls the WEEKLY `interest_over_time` for a small keyword set over the full
    window (the honest native granularity for a multi-year study);
  * retries on 429 with exponential backoff;
  * exits non-zero (and the research module skips silently) if Google blocks us —
    so the rest of the study is never held hostage to Google's rate limiter.

The values are Google's 0–100 *relative* interest (scaled within the query window).
A causal study must use only the *change/momentum* of this series, never the level
(the level is rescaled by the query window and is not comparable across pulls) —
the research module z-scores and differences it expandingly.

Keyword → asset mapping (for the research join):
    bitcoin  → BTC     ethereum → ETH     "crypto crash" → market-wide fear

Saves CSV: data/cache/gtrends.csv with columns [timestamp, <kw1>, <kw2>, ...]
(timestamp = epoch-ms at each weekly point, 00:00 UTC).

Usage:  python3 data/download_gtrends.py --keywords bitcoin ethereum "crypto crash"
Exits non-zero if nothing downloaded (offline / rate-limited).
"""

from __future__ import annotations
import argparse
import csv
import sys
import time
from pathlib import Path

from data.atomic_io import atomic_write

CACHE = Path(__file__).parent / "cache"
DEFAULT_KEYWORDS = ["bitcoin", "ethereum", "crypto crash"]
# Google Trends keyword -> the asset whose returns it should predict.
KEYWORD_ASSET = {"bitcoin": "BTC", "ethereum": "ETH", "crypto crash": "MARKET"}


def _safe_col(kw: str) -> str:
    return kw.replace(" ", "_")


def download(keywords: list[str], start: str, end: str, out_dir: Path) -> int:
    try:
        from pytrends.request import TrendReq
    except ImportError:
        print("pytrends not installed (pip install pytrends).", file=sys.stderr)
        return 0

    pytrends = TrendReq(hl="en-US", tz=0, timeout=(10, 30))
    timeframe = f"{start} {end}"
    frames = []
    # Google compares at most 5 terms per request and rescales WITHIN a request,
    # so we pull each keyword in its OWN request (each becomes a standalone 0–100
    # series). Momentum features are invariant to the per-series scaling.
    for kw in keywords:
        df = None
        for attempt in range(6):
            try:
                pytrends.build_payload([kw], timeframe=timeframe, geo="")
                df = pytrends.interest_over_time()
                break
            except Exception as e:  # pytrends raises ResponseError / 429 here
                wait = 5 * (attempt + 1)
                print(f"  '{kw}' retry {attempt+1}/6 after {wait}s ({e})", file=sys.stderr)
                time.sleep(wait)
        if df is None or df.empty or kw not in df.columns:
            print(f"  '{kw}': no data (blocked/empty)", file=sys.stderr)
            continue
        frames.append(df[[kw]].rename(columns={kw: _safe_col(kw)}))
        time.sleep(2)  # be gentle with the rate limiter

    if not frames:
        return 0

    import pandas as pd

    merged = pd.concat(frames, axis=1).sort_index()
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "gtrends.csv"
    with atomic_write(out, mode="w") as f:
        w = csv.writer(f)
        w.writerow(["timestamp"] + list(merged.columns))
        for ts, row in merged.iterrows():
            ts_ms = (
                int(pd.Timestamp(ts).tz_localize("UTC").timestamp() * 1000)
                if ts.tzinfo is None
                else int(ts.timestamp() * 1000)
            )
            w.writerow([ts_ms] + [("" if pd.isna(v) else int(v)) for v in row])
    print(
        f"Google Trends: wrote {len(merged)} weekly rows for "
        f"{list(merged.columns)} -> {out.name}"
    )
    return len(merged)


def load_gtrends():
    """Load the saved Google Trends CSV → DataFrame indexed by UTC timestamp.
    Columns are the (underscored) keywords; values are 0–100 relative interest."""
    import pandas as pd

    path = CACHE / "gtrends.csv"
    df = pd.read_csv(path)
    idx = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df = df.drop(columns=["timestamp"]).set_index(idx)
    df.index.name = "timestamp"
    return df.sort_index()


def main():
    from datetime import datetime, timezone

    ap = argparse.ArgumentParser()
    ap.add_argument("--keywords", nargs="+", default=DEFAULT_KEYWORDS)
    ap.add_argument("--start", default="2019-01-01")
    ap.add_argument("--end", default=None)
    args = ap.parse_args()
    end = args.end or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    if download(args.keywords, args.start, end, CACHE) == 0:
        print("No Google Trends data downloaded (offline / rate-limited).", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
