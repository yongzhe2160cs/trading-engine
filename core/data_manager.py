import os
import pandas as pd
import ccxt
from datetime import datetime, timezone
import time

# Repo root, so the default cache is repo-relative rather than a hardcoded path.
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAX_HISTORY_DAYS = 3650
MAX_RETRIES = 10
MAX_PAGES = 10_000
MAX_LIVE_LIMIT = 1000


class DataManager:
    """
    Manages historical data downloading, local caching in CSV format,
    and fetching live ticker/orderbook data using CCXT.
    """
    def __init__(self, cache_dir=None):
        self.cache_dir = cache_dir or os.path.join(_PROJECT_ROOT, "data", "cache")
        os.makedirs(self.cache_dir, exist_ok=True)
        # Default exchange to Kraken public endpoint (US friendly, unrestricted)
        self.exchange = ccxt.kraken({
            'enableRateLimit': True
        })

    def get_clean_filename(self, symbol, timeframe, start_str, end_str):
        # e.g., "BTC_USDT_1h_20250101_20260501.csv"
        safe_symbol = symbol.replace("/", "_").replace(":", "_")
        return f"{safe_symbol}_{timeframe}_{start_str}_{end_str}.csv"

    def fetch_historical_ohlcv(self, symbol="BTC/USDT", timeframe="1h",
                               start_date_str="2025-01-01", end_date_str="2026-05-01",
                               max_retries=3):
        """
        Fetches historical OHLCV data for a given symbol and timeframe.
        Saves locally as CSV and uses cache if available.
        """
        # Parse inputs
        start_dt = datetime.strptime(start_date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        end_dt = datetime.strptime(end_date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        if start_dt >= end_dt:
            raise ValueError("start date must be before end date")
        if (end_dt - start_dt).days > MAX_HISTORY_DAYS:
            raise ValueError(f"historical range must not exceed {MAX_HISTORY_DAYS} days")
        if not isinstance(max_retries, int) or isinstance(max_retries, bool) \
                or not 1 <= max_retries <= MAX_RETRIES:
            raise ValueError(f"max_retries must be between 1 and {MAX_RETRIES}")

        start_ms = int(start_dt.timestamp() * 1000)
        end_ms = int(end_dt.timestamp() * 1000)

        filename = self.get_clean_filename(symbol, timeframe, start_date_str, end_date_str)
        filepath = os.path.join(self.cache_dir, filename)

        if os.path.exists(filepath):
            print(f"Loading {symbol} {timeframe} data from local cache: {filepath}")
            df = pd.read_csv(filepath, parse_dates=['timestamp'], index_col='timestamp')
            # Ensure index is datetime
            df.index = pd.to_datetime(df.index)
            return df

        print(f"Downloading historical data for {symbol} ({timeframe}) from CCXT...")
        all_candles = []
        current_ms = start_ms
        pages = 0
        retries = 0

        # Determine appropriate timeframe duration in ms
        tf_ms = self.exchange.parse_timeframe(timeframe) * 1000
        if not isinstance(tf_ms, (int, float)) or tf_ms <= 0:
            raise ValueError(f"Unsupported timeframe: {timeframe}")

        while current_ms < end_ms:
            try:
                # CCXT fetch_ohlcv parameters: (symbol, timeframe, since, limit)
                candles = self.exchange.fetch_ohlcv(symbol, timeframe, since=current_ms, limit=1000)
                retries = 0
                if not candles:
                    break
                pages += 1
                if pages > MAX_PAGES:
                    raise ValueError(f"OHLCV pagination exceeded {MAX_PAGES} pages")

                # Check the last candle timestamp
                last_ms = candles[-1][0]

                # Add candles that are within our target end date
                for c in candles:
                    if c[0] <= end_ms:
                        all_candles.append(c)

                # If we're not moving forward, break to avoid infinite loop
                if last_ms <= current_ms:
                    raise ValueError("OHLCV pagination did not advance")

                current_ms = last_ms + tf_ms

                # Sleep briefly to respect rate limit
                time.sleep(self.exchange.rateLimit / 1000.0)

            except Exception as e:
                retries += 1
                if retries >= max_retries:
                    raise RuntimeError(
                        f"Historical OHLCV fetch failed after {retries} attempts") from e
                print(f"Error fetching OHLCV from CCXT: {e}")
                time.sleep(2)

        if not all_candles:
            raise ValueError(f"No historical data could be retrieved for {symbol} in the given range.")

        # Create DataFrame
        # CCXT returns: [timestamp, open, high, low, close, volume]
        df = pd.DataFrame(all_candles, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
        df.set_index('timestamp', inplace=True)

        # Drop duplicates
        df = df[~df.index.duplicated(keep='first')]
        df.sort_index(inplace=True)

        # Save to cache
        df.to_csv(filepath)
        print(f"Saved {len(df)} candles to cache: {filepath}")
        return df

    def fetch_live_ohlcv(self, symbol="BTC/USDT", timeframe="1m", limit=100):
        """
        Fetches the most recent live candles from the exchange (no caching).
        """
        if not isinstance(limit, int) or isinstance(limit, bool) \
                or not 1 <= limit <= MAX_LIVE_LIMIT:
            raise ValueError(f"limit must be between 1 and {MAX_LIVE_LIMIT}")
        try:
            candles = self.exchange.fetch_ohlcv(symbol, timeframe, limit=limit)
            df = pd.DataFrame(candles, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            df.set_index('timestamp', inplace=True)
            return df
        except Exception as e:
            print(f"Error fetching live OHLCV for {symbol}: {e}")
            return None

    def fetch_ticker(self, symbol="BTC/USDT"):
        """
        Fetches the current ticker (bid/ask/last price) for a symbol.
        """
        try:
            ticker = self.exchange.fetch_ticker(symbol)
            return {
                'symbol': symbol,
                'last': ticker.get('last'),
                'bid': ticker.get('bid'),
                'ask': ticker.get('ask'),
                'high': ticker.get('high'),
                'low': ticker.get('low'),
                'volume': ticker.get('baseVolume'),
                'timestamp': datetime.fromtimestamp(ticker.get('timestamp') / 1000.0, tz=timezone.utc) if ticker.get('timestamp') else datetime.now(timezone.utc)
            }
        except Exception as e:
            print(f"Error fetching live ticker for {symbol}: {e}")
            return None
