#!/usr/bin/env python3
"""
BTC dominance (BTC.D) from the Coin Metrics community API (public, no API key).

BTC.D = BTC market cap / total crypto market cap. The canonical commercial series
(TradingView's CRYPTOCAP:BTC.D) sums *thousands* of coins for the denominator and
is paywalled for history. We reconstruct a faithful, fully-keyless, reproducible
**major-coin dominance**: BTC market cap divided by the summed market cap of a
basket of the largest liquid coins (`CapMrktCurUSD`, confirmed available on the
community tier).

Why a basket is a sound proxy for the hypothesis under test:
  * The hypothesis is the BTC-vs-altcoin *rotation* effect ("when BTC.D rises,
    altcoins underperform"). The economically-relevant denominator is the set of
    risk alts capital actually rotates between — the top names — not the long tail
    of microcaps that are <1% of cap and pure noise.
  * The top ~15 coins are >80% of non-stablecoin market cap, so the *changes* in
    this basket dominance (the actual signal — see the research module, which uses
    the 1-day change / z-score, not the level) track the real BTC.D changes very
    closely.
  * Stablecoins are deliberately excluded: their cap moves with fiat
    inflow/outflow, not with the BTC-vs-alt risk rotation the signal is meant to
    capture. (Real BTC.D includes them, ~5–8%; documented caveat.)

Saves CSV: data/cache/btc_dominance.csv with columns
    [timestamp, btc_mcap, alt_mcap, total_mcap, btc_dom, n_assets]
where total_mcap = sum over the basket, btc_dom = btc_mcap / total_mcap in [0,1],
alt_mcap = total - btc, n_assets = how many basket members had data that day.

Usage:  python3 data/download_marketcap.py --start 2019-01-01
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
from datetime import datetime, timezone
from pathlib import Path

from data.atomic_io import atomic_write

API = "https://community-api.coinmetrics.io/v4/timeseries/asset-metrics"
CACHE = Path(__file__).parent / "cache"
_UA = {"User-Agent": "Mozilla/5.0", "Accept": "application/json"}

# Major-coin basket for the dominance denominator. Largest liquid non-stablecoin
# assets with Coin Metrics community coverage. Missing members on any given day are
# simply skipped (the denominator self-adjusts), so the series is robust to a coin
# not yet existing early in the sample. BTC is always first.
BASKET = [
    "btc",
    "eth",
    "sol",
    "bnb",
    "xrp",
    "ada",
    "doge",
    "ltc",
    "link",
    "dot",
    "avax",
    "trx",
    "bch",
    "xlm",
    "etc",
    "fil",
    "atom",
    "uni",
    "aave",
    "algo",
]


def _fetch_metric(asset: str, metric: str, start: str, end: str) -> dict[str, float]:
    """All daily values of one metric for one asset → {iso_time: value}."""
    out: dict[str, float] = {}
    next_url = None
    while True:
        url = next_url or (
            f"{API}?assets={asset}&metrics={metric}"
            f"&frequency=1d&start_time={start}&end_time={end}"
            f"&page_size=10000"
        )
        payload = None
        for attempt in range(5):
            try:
                req = urllib.request.Request(url, headers=_UA)
                with urllib.request.urlopen(req, timeout=40) as r:
                    payload = json.loads(r.read().decode())
                break
            except urllib.error.HTTPError as e:
                if e.code in (400, 403):
                    # asset/metric not covered on community tier — skip this asset
                    return out
                wait = 2**attempt
                print(f"  retry {attempt+1}/5 after {wait}s ({e})", file=sys.stderr)
                time.sleep(wait)
            except (urllib.error.URLError, TimeoutError) as e:
                wait = 2**attempt
                print(f"  retry {attempt+1}/5 after {wait}s ({e})", file=sys.stderr)
                time.sleep(wait)
        if payload is None:
            return out
        for row in payload.get("data", []):
            v = row.get(metric)
            if v not in (None, ""):
                out[row["time"]] = float(v)
        next_url = payload.get("next_page_url")
        if not next_url:
            break
        time.sleep(0.15)
    return out


def download(basket: list[str], start: str, end: str, out_dir: Path) -> int:
    metric = "CapMrktCurUSD"
    caps: dict[str, dict[str, float]] = {}
    for asset in basket:
        m = _fetch_metric(asset, metric, start, end)
        if m:
            caps[asset] = m
            print(f"  {asset}: {len(m)} daily market-cap rows", file=sys.stderr)
        time.sleep(0.1)

    if "btc" not in caps or not caps["btc"]:
        return 0

    # Union of all dates; compute dominance where BTC cap exists.
    all_times = sorted({t for a in caps.values() for t in a})
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "btc_dominance.csv"
    written = 0
    with atomic_write(out, mode="w") as f:
        w = csv.writer(f)
        w.writerow(["timestamp", "btc_mcap", "alt_mcap", "total_mcap", "btc_dom", "n_assets"])
        for t in all_times:
            btc = caps["btc"].get(t)
            if btc is None:
                continue
            members = [a[t] for a in caps.values() if t in a]
            total = sum(members)
            if total <= 0:
                continue
            ts_ms = int(datetime.fromisoformat(t.replace("Z", "+00:00")).timestamp() * 1000)
            w.writerow(
                [
                    ts_ms,
                    f"{btc:.2f}",
                    f"{total - btc:.2f}",
                    f"{total:.2f}",
                    f"{btc / total:.6f}",
                    len(members),
                ]
            )
            written += 1
    span = f"{all_times[0][:10]} → {all_times[-1][:10]}"
    print(f"BTC dominance: wrote {written} daily rows ({span}) -> {out.name}")
    return written


def load_btc_dominance():
    """Load the saved BTC-dominance CSV → DataFrame indexed by UTC timestamp.
    ``btc_dom`` is BTC market cap / basket total in [0,1]."""
    import pandas as pd

    path = CACHE / "btc_dominance.csv"
    df = pd.read_csv(path)
    idx = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df = df.drop(columns=["timestamp"]).set_index(idx)
    df.index.name = "timestamp"
    return df.sort_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--basket", nargs="+", default=BASKET)
    ap.add_argument("--start", default="2019-01-01")
    ap.add_argument("--end", default=None)
    args = ap.parse_args()
    end = args.end or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    n = download([a.lower() for a in args.basket], args.start, end, CACHE)
    if n == 0:
        print("No market-cap data downloaded (offline?).", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
