import numpy as np
import pandas as pd
from abc import ABC, abstractmethod

MAX_INDICATOR_PERIOD = 10_000


def _period(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{label} must be a positive integer")
    normalized = int(value)
    if not 1 <= normalized <= MAX_INDICATOR_PERIOD:
        raise ValueError(f"{label} must be between 1 and {MAX_INDICATOR_PERIOD}")
    return normalized


def _finite_float(value, label):
    if isinstance(value, bool):
        raise ValueError(f"{label} must be finite")
    try:
        normalized = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be finite") from exc
    if not np.isfinite(normalized):
        raise ValueError(f"{label} must be finite")
    return normalized


class BaseStrategy(ABC):
    """
    Abstract Base Class for all trading strategies.
    """
    def __init__(self, name="BaseStrategy"):
        self.name = name

    @abstractmethod
    def calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate technical indicators on historical data.
        """
        pass

    @abstractmethod
    def generate_signal(self, df: pd.DataFrame, current_idx: int) -> int:
        """
        Generate trading signal for a single bar index.
        Returns:
            1  for BUY / LONG
           -1  for SELL / SHORT (if shorting enabled)
            0  for NEUTRAL / NO SIGNAL
        """
        pass

class VATFMRStrategy(BaseStrategy):
    """
    Volatility-Adjusted Trend-Following & Mean-Reversion (VATFMR) Strategy.
    Combines:
      - 200 EMA as a macro trend filter.
      - 9 EMA / 21 EMA crossover for trend-following entries.
      - Bollinger Bands (20, 2) + RSI (14) for mean-reversion entries.
      - ATR (14) for dynamic stop-loss distance and position sizing.
    """
    def __init__(self, 
                 ema_long_period=200, 
                 ema_fast_period=9, 
                 ema_slow_period=21,
                 bb_period=20, 
                 bb_std=2.0,
                 rsi_period=14, 
                 rsi_oversold=30, 
                 rsi_overbought=70,
                 atr_period=14,
                 atr_multiplier=2.5,
                 risk_pc=0.015, # Risk 1.5% of equity per trade
                 enable_shorting=False):
        super().__init__(name="VATFMR")
        self.ema_long_period = _period(ema_long_period, "ema_long_period")
        self.ema_fast_period = _period(ema_fast_period, "ema_fast_period")
        self.ema_slow_period = _period(ema_slow_period, "ema_slow_period")
        if self.ema_fast_period >= self.ema_slow_period:
            raise ValueError("ema_fast_period must be less than ema_slow_period")
        self.bb_period = _period(bb_period, "bb_period")
        self.bb_std = _finite_float(bb_std, "bb_std")
        if self.bb_std <= 0:
            raise ValueError("bb_std must be positive")
        self.rsi_period = _period(rsi_period, "rsi_period")
        self.rsi_oversold = _finite_float(rsi_oversold, "rsi_oversold")
        self.rsi_overbought = _finite_float(rsi_overbought, "rsi_overbought")
        if not 0 <= self.rsi_oversold < self.rsi_overbought <= 100:
            raise ValueError("RSI thresholds must satisfy 0 <= oversold < overbought <= 100")
        self.atr_period = _period(atr_period, "atr_period")
        self.atr_multiplier = _finite_float(atr_multiplier, "atr_multiplier")
        if self.atr_multiplier <= 0:
            raise ValueError("atr_multiplier must be positive")
        self.risk_pc = _finite_float(risk_pc, "risk_pc")
        if not 0 < self.risk_pc <= 1:
            raise ValueError("risk_pc must be between 0 and 1")
        if not isinstance(enable_shorting, bool):
            raise ValueError("enable_shorting must be a boolean")
        self.enable_shorting = enable_shorting

    def calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculates indicators cleanly on the dataframe.
        """
        df = df.copy()
        
        # 1. EMAs
        df['ema_long'] = df['close'].ewm(span=self.ema_long_period, adjust=False).mean()
        df['ema_fast'] = df['close'].ewm(span=self.ema_fast_period, adjust=False).mean()
        df['ema_slow'] = df['close'].ewm(span=self.ema_slow_period, adjust=False).mean()
        
        # 2. RSI
        delta = df['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=self.rsi_period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=self.rsi_period).mean()
        rs = gain / (loss + 1e-10)
        df['rsi'] = 100 - (100 / (1 + rs))
        
        # 3. Bollinger Bands
        df['bb_mid'] = df['close'].rolling(window=self.bb_period).mean()
        df['bb_std'] = df['close'].rolling(window=self.bb_period).std()
        df['bb_upper'] = df['bb_mid'] + (self.bb_std * df['bb_std'])
        df['bb_lower'] = df['bb_mid'] - (self.bb_std * df['bb_std'])
        df['bb_bandwidth'] = (df['bb_upper'] - df['bb_lower']) / (df['bb_mid'] + 1e-10)
        
        # 4. ATR (Average True Range)
        df['tr1'] = df['high'] - df['low']
        df['tr2'] = (df['high'] - df['close'].shift(1)).abs()
        df['tr3'] = (df['low'] - df['close'].shift(1)).abs()
        df['tr'] = df[['tr1', 'tr2', 'tr3']].max(axis=1)
        df['atr'] = df['tr'].rolling(window=self.atr_period).mean()
        
        # Cleanup temporary columns
        df.drop(columns=['tr1', 'tr2', 'tr3', 'tr'], inplace=True, errors='ignore')
        
        # Fill NaN values with sensible defaults.
        # Forward-fill ONLY -- never bfill. Backfilling would pull
        # FUTURE indicator values into the warmup NaNs at the start of
        # the series (look-ahead leak). Leading NaNs are safe:
        # generate_signal() skips bars inside the indicator warmup.
        df.ffill(inplace=True)
        return df

    def generate_signal(self, df: pd.DataFrame, current_idx: int) -> int:
        """
        Evaluates signals on the bar at current_idx.
        Requires indicators to have been calculated already.
        """
        # Ensure we have enough data
        if current_idx < max(self.ema_long_period, self.bb_period, self.rsi_period, self.atr_period):
            return 0
            
        row = df.iloc[current_idx]
        prev_row = df.iloc[current_idx - 1]
        
        close = row['close']
        prev_close = prev_row['close']
        
        ema_long = row['ema_long']
        ema_fast = row['ema_fast']
        ema_slow = row['ema_slow']
        prev_ema_fast = prev_row['ema_fast']
        prev_ema_slow = prev_row['ema_slow']
        
        rsi = row['rsi']
        bb_upper = row['bb_upper']
        bb_lower = row['bb_lower']
        bb_bandwidth = row['bb_bandwidth']
        
        # Define market regime (consolidating vs. trending)
        # Standard threshold for BB bandwidth indicating low volatility / range-bound is 5% or simply the lower quartile.
        # We can use BB bandwidth < 0.05 to represent highly flat ranges, or combine trend and reversion directly.
        
        # --- TREND-FOLLOWING LOGIC ---
        # Long entry if price is above 200 EMA, and fast EMA crosses above slow EMA
        ema_crossover_long = (prev_ema_fast <= prev_ema_slow) and (ema_fast > ema_slow)
        if close > ema_long and ema_crossover_long and rsi < self.rsi_overbought:
            return 1 # BUY
            
        # Short entry if price is below 200 EMA, fast EMA crosses below slow EMA
        ema_crossover_short = (prev_ema_fast >= prev_ema_slow) and (ema_fast < ema_slow)
        if self.enable_shorting and close < ema_long and ema_crossover_short and rsi > self.rsi_oversold:
            return -1 # SELL / SHORT
            
        # --- MEAN-REVERSION LOGIC ---
        # If market is consolidating (no strong trend or extreme Bollinger Band squeeze)
        # Buy oversold levels at Bollinger Band bottom
        if rsi < self.rsi_oversold and close <= bb_lower:
            return 1 # BUY (Long)
            
        # Sell overbought levels at Bollinger Band top
        if self.enable_shorting and rsi > self.rsi_overbought and close >= bb_upper:
            return -1 # SELL / SHORT
            
        return 0 # NEUTRAL
