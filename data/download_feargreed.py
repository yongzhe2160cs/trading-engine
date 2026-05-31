#!/usr/bin/env python3
"""
Crypto Fear & Greed Index from Alternative.me (public, no API key).

Alternative.me publishes a single daily 0–100 sentiment index (0 = Extreme Fear,
100 = Extreme Greed) aggregated from volatility, momentum, social media, surveys,
BTC dominance and Google Trends. History runs back to 2018-02-01. The classic
behavioural-finance hypothesis is **contrarian**: extreme fear marks
capitulation/value (buy), extreme greed marks euphoria/distribution (sell).

Endpoint:  https://api.alternative.me/fng/?limit=0&format=json
  ``limit=0`` returns the FULL history. Each record:
      {"value": "23", "value_classification": "Extreme Fear",
       "timestamp": "1780099200", ...}
  The timestamp is the UTC day the value was published (00:00 UTC).

IMPORTANT leak note (handled in the research module, documented here): the index
value timestamped day D reflects market conditions *through* day D and is
published at/after day D's close. A causal study must therefore align value[D] to
predict returns from D onward (we use it to predict r_{D+1}, the next-day return),
which the research grid does by construction.

Saves CSV: data/cache/feargreed.csv with columns [timestamp, fng, classification]
(timestamp = epoch-ms at 00:00 UTC).

Usage:  python3 data/download_feargreed.py
Exits non-zero if nothing downloaded.
"""

from __future__ import annotations
import argparse
import csv
import sys
import time
import json
import urllib.request
import urllib.error
from pathlib import Path

from data.atomic_io import atomic_write

API = "https://api.alternative.me/fng/"
CACHE = Path(__file__).parent / "cache"
_UA = {"User-Agent": "Mozilla/5.0", "Accept": "application/json"}


def _fetch(limit: int = 0) -> list[dict]:
    url = f"{API}?limit={limit}&format=json"
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers=_UA)
            with urllib.request.urlopen(req, timeout=40) as r:
                return json.loads(r.read().decode()).get("data", [])
        except (urllib.error.URLError, TimeoutError, urllib.error.HTTPError) as e:
            wait = 2**attempt
            print(f"  retry {attempt+1}/5 after {wait}s ({e})", file=sys.stderr)
            time.sleep(wait)
    raise RuntimeError("failed to fetch Fear & Greed index")


def download(out_dir: Path) -> int:
    data = _fetch(limit=0)
    if not data:
        return 0
    # API returns newest-first; sort ascending by timestamp.
    rows = sorted(
        (
            {
                "ts": int(d["timestamp"]) * 1000,
                "fng": int(d["value"]),
                "cls": d.get("value_classification", ""),
            }
            for d in data
            if d.get("value") not in (None, "")
        ),
        key=lambda r: r["ts"],
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "feargreed.csv"
    with atomic_write(out, mode="w") as f:
        w = csv.writer(f)
        w.writerow(["timestamp", "fng", "classification"])
        for r in rows:
            w.writerow([r["ts"], r["fng"], r["cls"]])
    from datetime import datetime, timezone

    span0 = datetime.fromtimestamp(rows[0]["ts"] / 1000, timezone.utc)
    span1 = datetime.fromtimestamp(rows[-1]["ts"] / 1000, timezone.utc)
    print(
        f"Fear & Greed: wrote {len(rows)} daily rows "
        f"({span0:%Y-%m-%d} → {span1:%Y-%m-%d}) -> {out.name}"
    )
    return len(rows)


def load_feargreed():
    """Load the saved Fear & Greed CSV → DataFrame indexed by UTC timestamp.
    ``fng`` is the 0–100 index (0 = extreme fear, 100 = extreme greed)."""
    import pandas as pd

    path = CACHE / "feargreed.csv"
    df = pd.read_csv(path)
    idx = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df = df.drop(columns=["timestamp"]).set_index(idx)
    df.index.name = "timestamp"
    return df.sort_index()


def main():
    argparse.ArgumentParser().parse_args()
    if download(CACHE) == 0:
        print("No Fear & Greed data downloaded (offline?).", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
