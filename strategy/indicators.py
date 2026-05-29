"""
Vectorised indicator calculations on a OHLCV DataFrame.
All functions return a new Series aligned to df.index.
"""
import pandas as pd
import numpy as np


def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    return tr.ewm(com=period - 1, min_periods=period).mean()


def volume_ratio(volume: pd.Series, period: int = 20) -> pd.Series:
    """Current volume / rolling-average volume (> 1 = above average)."""
    return volume / volume.rolling(period).mean()


def add_indicators(df: pd.DataFrame, p) -> pd.DataFrame:
    """
    Enrich an OHLCV DataFrame with all strategy indicators.
    *p* is a StrategyParams instance.
    """
    df = df.copy()
    c = df["close"]
    df["ema_fast"]   = ema(c, p.ema_fast)
    df["ema_slow"]   = ema(c, p.ema_slow)
    df["ema_trend"]  = ema(c, p.ema_trend)
    df["rsi"]        = rsi(c, p.rsi_period)
    df["atr"]        = atr(df["high"], df["low"], c, p.atr_period)
    df["vol_ratio"]  = volume_ratio(df["volume"], p.volume_ma)
    # Derived
    df["ema_bull"]   = df["ema_fast"] > df["ema_slow"]          # fast > slow → bullish
    df["trend_bull"] = c > df["ema_trend"]                       # price above 200 EMA
    df["ema_cross_up"]   = df["ema_bull"] & ~df["ema_bull"].shift(1).fillna(False)
    df["ema_cross_down"] = ~df["ema_bull"] & df["ema_bull"].shift(1).fillna(True)
    return df.dropna()
