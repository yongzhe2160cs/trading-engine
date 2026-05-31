import sys
import os

# Add parent directory to system path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config.settings import StrategyParams
from data.fetcher import fetch_ohlcv
from strategy.indicators import add_indicators
from backtest.engine import run_backtest
from backtest.optimizer import grid_search


def run_unified_tests():
    print("==================================================")
    print("🔍 INTEGRATION TEST SUITE: UNIFIED BYBIT FUTURES ENGINE")
    print("==================================================")

    symbol = "BTC/USDT"
    # Bybit perpetual format
    bybit_symbol = f"{symbol}:{symbol.split('/')[-1]}"
    timeframe = "1h"

    # 1. Test Fetching Data via CCXT and parquet cache
    print("\n[STEP 1] Testing Data Fetcher (Bybit / CCXT)...")
    try:
        # Fetch last 60 days to execute backtest trades
        df = fetch_ohlcv(bybit_symbol, timeframe, since_days=60)
        print(f"✅ Success! Fetched {len(df)} candles.")
        print(df.head(2))
    except Exception as e:
        print(f"❌ Failed to fetch candles: {e}")
        return False

    # 2. Test Indicators Enrichment
    print("\n[STEP 2] Testing Technical Indicators Enrichment...")
    params = StrategyParams()
    try:
        df_ind = add_indicators(df, params)
        print("✅ Indicators enriched successfully!")
        required = [
            "ema_fast",
            "ema_slow",
            "ema_trend",
            "rsi",
            "atr",
            "vol_ratio",
            "ema_cross_up",
            "ema_cross_down",
        ]
        for r in required:
            if r not in df_ind.columns:
                print(f"❌ Missing indicator: {col}")
                return False
        print(f"Indicators checked out: {required}")
    except Exception as e:
        print(f"❌ Indicator calculations failed: {e}")
        return False

    # 3. Test Backtester Engine
    print("\n[STEP 3] Testing Event-Driven Perpetual Futures Backtester...")
    try:
        res = run_backtest(df, bybit_symbol, params=params, initial_equity=10000.0)
        m = res.metrics()
        print("✅ Perpetual Futures backtester completed successfully!")
        print(f"Total Trades Run: {m.get('n_trades')}")
        print(f"Final Account Equity: ${m.get('final_equity')}")
        print(f"Drawdown Peak: {m.get('max_drawdown')}")
    except Exception as e:
        print(f"❌ Backtest execution failed: {e}")
        return False

    # 4. Test Grid Search Optimizer
    print("\n[STEP 4] Testing Parameter Optimizer Grid Search...")
    try:
        best_p, best_score, results_df = grid_search(df, bybit_symbol)
        print("✅ Parameter Optimizer Grid Search successfully completed!")
        print(f"Optimal Parameters: {best_p}")
        print(f"Top 3 Combinations:\n{results_df.head(3)}")
    except Exception as e:
        print(f"❌ Optimizer execution failed: {e}")
        return False

    print("\n==================================================")
    print("🎉 ALL UNIFIED ENGINE INTEGRATION TESTS PASSED!")
    print("==================================================")
    return True


if __name__ == "__main__":
    success = run_unified_tests()
    sys.exit(0 if success else 1)
