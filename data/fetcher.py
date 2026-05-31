"""
OHLCV data fetcher via CCXT.
Caches to parquet files; only fetches incremental updates.

ccxt is imported lazily (inside _make_exchange) so this module can be imported
without ccxt installed — e.g. for offline backtests that use data.csv_loader.
"""
from __future__ import annotations
import re
import time
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, timezone

import config.settings as settings
from config.settings import DATA_DIR, LOOKBACK_DAYS
from utils.logger import get_logger

log = get_logger("fetcher")
MAX_SINCE_DAYS = 3650
MAX_RETRIES = 10
MAX_PAGES = 10_000


def _timeframe_delta(timeframe: str) -> pd.Timedelta:
    if not isinstance(timeframe, str):
        raise ValueError(f"Unsupported timeframe: {timeframe!r}")
    match = re.fullmatch(r"(\d+)([mhdw])", timeframe)
    if not match:
        raise ValueError(f"Unsupported timeframe: {timeframe}")
    value, unit = match.groups()
    if int(value) <= 0:
        raise ValueError(f"Unsupported timeframe: {timeframe}")
    return pd.Timedelta(int(value), unit={"m": "minutes", "h": "hours",
                                          "d": "days", "w": "weeks"}[unit])


def _validate_ohlcv(df: pd.DataFrame, source: str) -> pd.DataFrame:
    """Reject malformed cache or exchange candles before strategy code sees them."""
    required = ["open", "high", "low", "close", "volume"]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"{source} missing OHLCV column(s): {missing}")
    if not isinstance(df.index, pd.DatetimeIndex) or df.index.isna().any():
        raise ValueError(f"{source} contains invalid timestamps")
    values = df[required].apply(pd.to_numeric, errors="coerce")
    prices = values[["open", "high", "low", "close"]]
    invalid = (
        ~np.isfinite(values).all(axis=1)
        | (prices <= 0).any(axis=1)
        | (values["volume"] < 0)
        | (values["high"] < prices[["open", "low", "close"]].max(axis=1))
        | (values["low"] > prices[["open", "high", "close"]].min(axis=1))
    )
    if invalid.any():
        raise ValueError(f"{source} contains {int(invalid.sum())} invalid OHLCV row(s)")
    return values


def _drop_incomplete_last(df: pd.DataFrame, timeframe: str,
                          now: pd.Timestamp | None = None) -> pd.DataFrame:
    """Remove candles whose close time is still in the future."""
    if df.empty:
        return df
    now = now if now is not None else pd.Timestamp.now(tz="UTC")
    index = df.index.tz_localize("UTC") if df.index.tz is None else df.index.tz_convert("UTC")
    return df.loc[index + _timeframe_delta(timeframe) <= now]


def _cache_file(exchange_id: str, symbol: str, timeframe: str, market_type: str) -> Path:
    safe_symbol = symbol.replace("/", "_").replace(":", "_")
    return DATA_DIR / f"{exchange_id}_{market_type}_{safe_symbol}_{timeframe}.parquet"


def _make_exchange(testnet: bool | None = None):
    import ccxt
    if testnet is None:
        testnet = settings.TESTNET
    ex = getattr(ccxt, settings.EXCHANGE_ID)({
        "apiKey": settings.API_KEY,
        "secret": settings.API_SECRET,
        "enableRateLimit": True,
        "options": {"defaultType": "linear"},  # USDT-margined perpetuals
    })
    if testnet:
        ex.set_sandbox_mode(True)
    return ex


def fetch_ohlcv(
    symbol: str,
    timeframe: str = "1h",
    since_days: int = LOOKBACK_DAYS,
    exchange: ccxt.Exchange = None,
    max_retries: int = 3,
) -> pd.DataFrame:
    """
    Fetch OHLCV for *symbol* going back *since_days* days.
    Returns DataFrame with columns: [open, high, low, close, volume].
    Uses parquet cache and only fetches new candles.
    """
    _timeframe_delta(timeframe)
    if not isinstance(since_days, int) or isinstance(since_days, bool) \
            or not 1 <= since_days <= MAX_SINCE_DAYS:
        raise ValueError(f"since_days must be between 1 and {MAX_SINCE_DAYS}")
    if not isinstance(max_retries, int) or isinstance(max_retries, bool) \
            or not 1 <= max_retries <= MAX_RETRIES:
        raise ValueError(f"max_retries must be between 1 and {MAX_RETRIES}")
    exchange = exchange or _make_exchange()
    market_type = "linear" if exchange.id == "bybit" else "spot"
    cache_file = _cache_file(exchange.id, symbol, timeframe, market_type)

    requested_since_ms = int(
        (datetime.now(timezone.utc).timestamp() - since_days * 86400) * 1000
    )
    since_ms = requested_since_ms

    # Load cached data if available
    existing = pd.DataFrame()
    if cache_file.exists():
        existing = pd.read_parquet(cache_file)
        if not existing.empty:
            existing = _validate_ohlcv(existing, f"cache {cache_file}").sort_index()
            existing = existing[~existing.index.duplicated(keep="last")]
            existing = _drop_incomplete_last(existing, timeframe)
        if not existing.empty:
            last_ts = int(existing.index[-1].timestamp() * 1000)
            since_ms = last_ts + 1  # fetch only new candles
            log.debug(f"Cache hit for {symbol} {timeframe}, fetching from {datetime.fromtimestamp(since_ms/1000)}")

    # Paginate fetch
    all_candles = []
    retries = 0
    pages = 0
    while True:
        try:
            candles = exchange.fetch_ohlcv(symbol, timeframe, since=since_ms, limit=1000)
            retries = 0
        except Exception as e:
            err_str = str(e)
            if exchange.id == 'bybit' and ("403" in err_str or "Forbidden" in err_str or "restricted" in err_str or "CloudFront" in err_str or "Service unavailable" in err_str):
                log.warning("⚠️ Bybit public endpoints are geographically blocked from your U.S./restricted location.")
                log.warning("🔄 Automatically falling back to Kraken public endpoints for public data fetching...")
                import ccxt
                exchange = ccxt.kraken({'enableRateLimit': True})
                symbol = symbol.split(":")[0] # BTC/USDT:USDT -> BTC/USDT
                cache_file = _cache_file(exchange.id, symbol, timeframe, "spot")
                existing = pd.DataFrame()
                since_ms = requested_since_ms
                continue
            retries += 1
            if retries >= max_retries:
                raise RuntimeError(f"Fetch failed {symbol} after {retries} attempts") from e
            log.warning(f"Fetch error {symbol}: {e}. Retrying in 5s…")
            time.sleep(5)
            continue

        if not candles:
            break
        pages += 1
        if pages > MAX_PAGES:
            raise ValueError(f"OHLCV pagination exceeded {MAX_PAGES} pages for {symbol}")
        all_candles.extend(candles)
        next_since_ms = candles[-1][0] + 1
        if next_since_ms <= since_ms:
            raise ValueError(f"Non-advancing OHLCV pagination for {symbol} {timeframe}")
        since_ms = next_since_ms
        if len(candles) < 1000:
            break
        time.sleep(exchange.rateLimit / 1000)

    if not all_candles:
        if not existing.empty:
            return existing
        raise ValueError(f"No data returned for {symbol} {timeframe}")

    new_df = pd.DataFrame(
        all_candles, columns=["timestamp", "open", "high", "low", "close", "volume"]
    )
    new_df["timestamp"] = pd.to_datetime(new_df["timestamp"], unit="ms", utc=True)
    new_df.set_index("timestamp", inplace=True)

    # Merge and deduplicate
    df = pd.concat([existing, new_df]).sort_index()
    df = df[~df.index.duplicated(keep="last")]

    df = _drop_incomplete_last(df, timeframe)
    if df.empty:
        raise ValueError(f"No completed candles returned for {symbol} {timeframe}")
    df = _validate_ohlcv(df, f"fetch {symbol} {timeframe}")

    df.to_parquet(cache_file)
    log.info(f"Fetched {symbol} {timeframe}: {len(df)} candles ({df.index[0]} → {df.index[-1]})")
    return df


def fetch_multiple(
    symbols: list[str],
    timeframe: str = "1h",
    since_days: int = LOOKBACK_DAYS,
) -> dict[str, pd.DataFrame]:
    """Fetch OHLCV for multiple symbols, sharing one exchange instance."""
    exchange = _make_exchange()
    result = {}
    for sym in symbols:
        try:
            result[sym] = fetch_ohlcv(sym, timeframe, since_days, exchange)
        except Exception as e:
            log.error(f"Failed to fetch {sym}: {e}")
    return result
