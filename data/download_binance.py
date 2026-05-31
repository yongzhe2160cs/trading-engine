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
import csv
import math
import re
import sys
import time
import urllib.request
import urllib.error
from datetime import datetime, timezone
from pathlib import Path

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
    "1m": 60_000, "5m": 300_000, "15m": 900_000, "30m": 1_800_000,
    "1h": 3_600_000, "4h": 14_400_000, "1d": 86_400_000,
}
MAX_PAGES = 10_000
MAX_HISTORY_DAYS = 3650


def _validate_row(row) -> list:
    if not isinstance(row, (list, tuple)) or len(row) < 6:
        raise ValueError("Binance payload contains a malformed kline row")
    if isinstance(row[0], bool):
        raise ValueError("Binance payload contains an invalid timestamp")
    try:
        timestamp = int(row[0])
        values = [float(value) for value in row[1:6]]
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Binance payload contains a malformed kline row") from exc
    open_, high, low, close, volume = values
    if timestamp < 0 or not all(math.isfinite(value) for value in values):
        raise ValueError("Binance payload contains an invalid kline row")
    if min(open_, high, low, close) <= 0 or volume < 0 \
            or high < max(open_, low, close) or low > min(open_, high, close):
        raise ValueError("Binance payload contains an invalid kline row")
    return [timestamp, open_, high, low, close, volume]


def _to_ms(date_str: str) -> int:
    dt = datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


def _fetch_page(symbol: str, interval: str, start_ms: int, limit: int = 1000):
    url = (f"{BASE}?symbol={symbol}&interval={interval}"
           f"&startTime={start_ms}&limit={limit}")
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                import json
                return json.loads(r.read().decode())
        except (urllib.error.URLError, TimeoutError) as e:
            wait = 2 ** attempt
            print(f"  retry {attempt+1}/5 after {wait}s ({e})", file=sys.stderr)
            time.sleep(wait)
    raise RuntimeError(f"failed to fetch {symbol} @ {start_ms}")


def download(symbol: str, interval: str, start_ms: int, out_dir: Path) -> Path:
    if not isinstance(symbol, str) or not re.fullmatch(r"[A-Z0-9]{1,20}", symbol):
        raise ValueError("symbol must contain 1-20 uppercase letters or digits")
    if interval not in _INTERVAL_MS:
        raise ValueError(f"unsupported interval: {interval}")
    if not isinstance(start_ms, int) or isinstance(start_ms, bool) or start_ms < 0:
        raise ValueError("start_ms must be a non-negative integer")
    step = _INTERVAL_MS[interval]
    now_ms = int(time.time() * 1000)
    if start_ms >= now_ms:
        raise ValueError("start_ms must be before the current time")
    if now_ms - start_ms > MAX_HISTORY_DAYS * 86_400_000:
        raise ValueError(f"history range must not exceed {MAX_HISTORY_DAYS} days")
    rows: list = []
    cursor = start_ms
    pages = 0
    while cursor < now_ms:
        pages += 1
        if pages > MAX_PAGES:
            raise ValueError(f"Binance pagination exceeded {MAX_PAGES} pages")
        page = _fetch_page(symbol, interval, cursor)
        if not page:
            break
        if not isinstance(page, list):
            raise ValueError("Binance payload must be a list")
        normalized = [_validate_row(row) for row in page]
        rows.extend(normalized)
        last_open = normalized[-1][0]
        next_cursor = last_open + step
        if next_cursor <= cursor:
            raise ValueError("Binance pagination did not advance")
        cursor = next_cursor
        # Binance returns up to 1000; if fewer, we've reached the present.
        if len(page) < 1000:
            break
        time.sleep(0.25)  # be polite to the public endpoint

    if not rows:
        raise ValueError(f"No Binance candles returned for {symbol} {interval}")

    # Dedupe by open time (cursor overlap-safe) and sort.
    seen = {}
    for k in rows:
        seen[int(k[0])] = k
    rows = [seen[t] for t in sorted(seen)]

    label = PERP_LABEL.get(symbol, symbol)
    out_path = out_dir / f"{label}_{interval}.csv"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["timestamp", "open", "high", "low", "close", "volume"])
        for k in rows:
            # kline: [openTime, o, h, l, c, v, closeTime, ...]
            w.writerow([k[0], k[1], k[2], k[3], k[4], k[5]])
    span0 = datetime.fromtimestamp(rows[0][0] / 1000, timezone.utc)
    span1 = datetime.fromtimestamp(rows[-1][0] / 1000, timezone.utc)
    print(f"{symbol:10s} → {out_path.name}: {len(rows)} candles "
          f"({span0:%Y-%m-%d} → {span1:%Y-%m-%d})")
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
