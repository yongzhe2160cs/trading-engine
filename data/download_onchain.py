#!/usr/bin/env python3
"""
On-chain metrics from the Coin Metrics community API (public, no API key).

The task suggested Glassnode, but Glassnode's free tier still requires an account
API key (the keyless endpoint returns 401). Coin Metrics' *community* API is
genuinely keyless and exposes a subset of the same fundamentals. We pull the
metrics that survive the community-tier permission check and that have a plausible
behavioural-finance link to forward returns:

  * CapMVRVCur   — MVRV ratio (market cap / realised cap). The canonical on-chain
                   valuation oscillator: high MVRV = holders deep in profit
                   (euphoria / distribution risk), low MVRV = capitulation/value.
  * FlowInExNtv  — coins flowing INTO exchanges (native units). Rising inflow is
                   classically read as sell-side pressure (coins moved to sell).
  * FlowOutExNtv — coins flowing OUT of exchanges. Outflow = accumulation/HODL.
                   Net exchange flow = FlowIn − FlowOut (the task's "netflow").
  * AdrActCnt    — active addresses: a network-usage / demand proxy.
  * TxCnt        — transaction count: throughput / activity proxy.

(SOPR, NVT, realised cap, fee metrics are gated to paid tiers — 'forbidden' on
the community key — so they are out of scope here; documented in the findings.)

Only BTC and ETH have a meaningful on-chain footprint here (SOL's Coin Metrics
coverage is thin); the study focuses on those two assets, daily frequency.

Saves CSV: data/cache/<base>_onchain.csv  with columns
    [timestamp, mvrv, flow_in, flow_out, net_flow, active_addr, tx_cnt]
(timestamp = epoch-ms at 00:00 UTC; net_flow = flow_in − flow_out).

Usage:  python3 data/download_onchain.py --assets btc eth --start 2021-01-01
Exits non-zero if nothing downloaded.
"""
from __future__ import annotations
import argparse
import csv
import math
import re
import sys
import time
import json
import urllib.request
import urllib.error
from urllib.parse import urlparse
from datetime import datetime, timezone
from pathlib import Path

API = "https://community-api.coinmetrics.io/v4/timeseries/asset-metrics"
CACHE = Path(__file__).parent / "cache"
_UA = {"User-Agent": "Mozilla/5.0", "Accept": "application/json"}
MAX_PAGES = 1000
MAX_RECORDS = 1_000_000
MAX_HISTORY_DAYS = 10_000

# Coin Metrics metric id -> our column name. All confirmed available on the
# community (keyless) tier.
METRICS = {
    "CapMVRVCur": "mvrv",
    "FlowInExNtv": "flow_in",
    "FlowOutExNtv": "flow_out",
    "AdrActCnt": "active_addr",
    "TxCnt": "tx_cnt",
}


def _date(value: str, label: str) -> datetime:
    try:
        return datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must use YYYY-MM-DD format") from exc


def _next_page_url(value):
    if value in (None, ""):
        return None
    if not isinstance(value, str):
        raise ValueError("next_page_url must be a string")
    parsed = urlparse(value)
    if parsed.scheme != "https" or parsed.netloc != "community-api.coinmetrics.io":
        raise ValueError("next_page_url must use the Coin Metrics community API")
    return value


def _fetch_page(asset: str, metrics: str, start: str, end: str,
                next_url: str | None) -> dict:
    url = next_url or (f"{API}?assets={asset}&metrics={metrics}"
                       f"&frequency=1d&start_time={start}&end_time={end}"
                       f"&page_size=10000")
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers=_UA)
            with urllib.request.urlopen(req, timeout=40) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            if e.code == 403:
                raise RuntimeError("forbidden (metric not on community tier)")
            wait = 2 ** attempt
            print(f"  retry {attempt+1}/5 after {wait}s ({e})", file=sys.stderr)
            time.sleep(wait)
        except (urllib.error.URLError, TimeoutError) as e:
            wait = 2 ** attempt
            print(f"  retry {attempt+1}/5 after {wait}s ({e})", file=sys.stderr)
            time.sleep(wait)
    raise RuntimeError(f"failed to fetch on-chain {asset}")


def download(asset: str, start: str, end: str, out_dir: Path) -> int:
    if not isinstance(asset, str) or not re.fullmatch(r"[a-z0-9_-]{1,20}", asset):
        raise ValueError("asset must contain 1-20 lowercase letters, digits, underscores, or hyphens")
    start_dt = _date(start, "start")
    end_dt = _date(end, "end")
    if start_dt >= end_dt:
        raise ValueError("start must be before end")
    if (end_dt - start_dt).days > MAX_HISTORY_DAYS:
        raise ValueError(f"history range must not exceed {MAX_HISTORY_DAYS} days")

    metrics = ",".join(METRICS)
    records: dict[str, dict] = {}  # iso-time -> {col: value}
    next_url = None
    seen_urls = set()
    pages = 0
    while True:
        pages += 1
        if pages > MAX_PAGES:
            raise ValueError(f"on-chain pagination exceeded {MAX_PAGES} pages")
        payload = _fetch_page(asset, metrics, start, end, next_url)
        if not isinstance(payload, dict) or not isinstance(payload.get("data", []), list):
            raise ValueError("on-chain payload must contain a data list")
        for row in payload.get("data", []):
            if not isinstance(row, dict) or not isinstance(row.get("time"), str):
                raise ValueError("on-chain payload contains a malformed row")
            t = row["time"]
            rec = records.setdefault(t, {})
            for cm_id, col in METRICS.items():
                if cm_id in row and row[cm_id] not in (None, ""):
                    value = float(row[cm_id])
                    if not math.isfinite(value):
                        raise ValueError("on-chain payload contains a non-finite metric")
                    rec[col] = value
            if len(records) > MAX_RECORDS:
                raise ValueError(f"on-chain payload exceeded {MAX_RECORDS} records")
        next_url = _next_page_url(payload.get("next_page_url"))
        if not next_url:
            break
        if next_url in seen_urls:
            raise ValueError("on-chain pagination did not advance")
        seen_urls.add(next_url)
        time.sleep(0.2)

    if not records:
        return 0
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{asset}_onchain.csv"
    cols = ["mvrv", "flow_in", "flow_out", "net_flow", "active_addr", "tx_cnt"]
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["timestamp"] + cols)
        for t in sorted(records):
            rec = records[t]
            fi, fo = rec.get("flow_in"), rec.get("flow_out")
            rec["net_flow"] = (fi - fo) if (fi is not None and fo is not None) else None
            ts_ms = int(datetime.fromisoformat(t.replace("Z", "+00:00"))
                        .timestamp() * 1000)
            w.writerow([ts_ms] + [rec.get(c, "") for c in cols])
    print(f"{asset}: wrote {len(records)} daily on-chain rows -> {out.name}")
    return len(records)


def load_onchain_csv(asset: str):
    """Load a saved on-chain CSV → DataFrame indexed by UTC timestamp."""
    import pandas as pd
    path = CACHE / f"{asset}_onchain.csv"
    df = pd.read_csv(path)
    idx = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df = df.drop(columns=["timestamp"]).set_index(idx)
    df.index.name = "timestamp"
    return df.sort_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", nargs="+", default=["btc", "eth"])
    ap.add_argument("--start", default="2021-01-01")
    ap.add_argument("--end", default=None)
    args = ap.parse_args()
    end = args.end or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    out_dir = CACHE
    total = 0
    for a in args.assets:
        try:
            total += download(a, args.start, end, out_dir)
        except Exception as e:
            print(f"{a}: FAILED -- {e}", file=sys.stderr)
    if total == 0:
        print("No on-chain data downloaded (offline?).", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
