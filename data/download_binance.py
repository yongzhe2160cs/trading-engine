#!/usr/bin/env python3
"""
Download real OHLCV history from Binance's public market-data mirror.

Uses ``data-api.binance.vision`` (the keyless public data endpoint) so it works
without an API key and from regions where the main api.binance.com is
geo-restricted. Paginates forward in 1000-candle pages from --start to now and
writes CSV in the cache convention ``{SYMBOL}_{timeframe}.csv`` expected by
data.csv_loader / run_backtest_csv.

Examples:
  python -m data.download_binance --symbols BTCUSDT ETHUSDT SOLUSDT \
      --interval 1h --start 2021-01-01
"""

from __future__ import annotations

import argparse
import sys
import time
import urllib.request
import urllib.error
from datetime import datetime, timezone
from pathlib import Path

from data.atomic_io import atomic_write_csv

BASE = "https://data-api.binance.vision/api/v3/klines"
# Bybit-style perp symbol label that config.SYMBOLS uses, keyed by spot symbol.
# Majors plus the wider liquid-altcoin universe used by run_tsmom_universe.py.
PERP_LABEL = {
    "BTCUSDT": "BTC_USDT_USDT",
    "ETHUSDT": "ETH_USDT_USDT",
    "SOLUSDT": "SOL_USDT_USDT",
    "BNBUSDT": "BNB_USDT_USDT",
    "XRPUSDT": "XRP_USDT_USDT",
    "ADAUSDT": "ADA_USDT_USDT",
    "DOGEUSDT": "DOGE_USDT_USDT",
    "LTCUSDT": "LTC_USDT_USDT",
    "LINKUSDT": "LINK_USDT_USDT",
    "DOTUSDT": "DOT_USDT_USDT",
    "AVAXUSDT": "AVAX_USDT_USDT",
}
_INTERVAL_MS = {
    "1m": 60_000,
    "5m": 300_000,
    "15m": 900_000,
    "30m": 1_800_000,
    "1h": 3_600_000,
    "4h": 14_400_000,
    "1d": 86_400_000,
}


def _to_ms(date_str: str) -> int:
    dt = datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


def _fetch_page(symbol: str, interval: str, start_ms: int, limit: int = 1000):
    url = f"{BASE}?symbol={symbol}&interval={interval}" f"&startTime={start_ms}&limit={limit}"
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                import json

                return json.loads(r.read().decode())
        except (urllib.error.URLError, TimeoutError) as e:
            wait = 2**attempt
            print(f"  retry {attempt+1}/5 after {wait}s ({e})", file=sys.stderr)
            time.sleep(wait)
    raise RuntimeError(f"failed to fetch {symbol} @ {start_ms}")


def download(symbol: str, interval: str, start_ms: int, out_dir: Path) -> Path:
    step = _INTERVAL_MS[interval]
    now_ms = int(time.time() * 1000)
    rows: list = []
    cursor = start_ms
    while cursor < now_ms:
        page = _fetch_page(symbol, interval, cursor)
        if not page:
            break
        rows.extend(page)
        last_open = page[-1][0]
        cursor = last_open + step
        # Binance returns up to 1000; if fewer, we've reached the present.
        if len(page) < 1000:
            break
        time.sleep(0.25)  # be polite to the public endpoint

    # Dedupe by open time (cursor overlap-safe) and sort.
    seen = {}
    for k in rows:
        seen[int(k[0])] = k
    rows = [seen[t] for t in sorted(seen)]

    label = PERP_LABEL.get(symbol, symbol)
    out_path = out_dir / f"{label}_{interval}.csv"
    # Atomic write: a crash mid-write must not truncate an existing cache file
    # (atomic_write_csv creates the parent dir, writes a temp file, fsyncs, then
    # os.replace-s it onto out_path). kline rows are [openTime, o, h, l, c, v, ...].
    atomic_write_csv(
        out_path,
        ([k[0], k[1], k[2], k[3], k[4], k[5]] for k in rows),
        header=["timestamp", "open", "high", "low", "close", "volume"],
    )
    span0 = datetime.fromtimestamp(rows[0][0] / 1000, timezone.utc)
    span1 = datetime.fromtimestamp(rows[-1][0] / 1000, timezone.utc)
    print(
        f"{symbol:10s} → {out_path.name}: {len(rows)} candles "
        f"({span0:%Y-%m-%d} → {span1:%Y-%m-%d})"
    )
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT", "SOLUSDT"])
    ap.add_argument("--interval", default="1h")
    ap.add_argument("--start", default="2021-01-01")
    ap.add_argument("--out", default=str(Path(__file__).parent / "cache"))
    args = ap.parse_args()

    start_ms = _to_ms(args.start)
    out_dir = Path(args.out)
    for sym in args.symbols:
        download(sym, args.interval, start_ms, out_dir)


if __name__ == "__main__":
    main()
