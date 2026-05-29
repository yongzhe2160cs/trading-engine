"""
Signal generation: returns a DataFrame with columns
  [signal, sl_price, tp_price]

signal:  +1 = long entry, -1 = short entry, 0 = no trade
"""
import pandas as pd
import numpy as np
from config.settings import STRATEGY as P


def generate_signals(df: pd.DataFrame, params=None) -> pd.DataFrame:
    """
    Entry logic (all conditions must hold):

    LONG:
      1. EMA fast crossed ABOVE slow on this candle
      2. Price is ABOVE the 200-EMA (trend filter)
      3. RSI is between 40 and p.rsi_ob  (not overbought, not in freefall)
      4. Volume ratio > 1.0  (above-average volume confirms breakout)

    SHORT:
      1. EMA fast crossed BELOW slow
      2. Price is BELOW the 200-EMA
      3. RSI is between p.rsi_os and 60
      4. Volume ratio > 1.0

    Stop-loss  : ATR-based (entry ± atr_sl_mult * ATR)
    Take-profit: ATR-based (entry ± atr_tp_mult * ATR)
    """
    p = params or P
    df = df.copy()

    adx_ok = (
        (df["adx"] > p.adx_threshold)
        if getattr(p, "adx_filter", False) and "adx" in df.columns
        else pd.Series(True, index=df.index)
    )

    long_cond = (
        df["ema_cross_up"]
        & df["trend_bull"]
        & df["rsi"].between(40, p.rsi_ob)
        & (df["vol_ratio"] > 1.0)
        & adx_ok
    )
    short_cond = (
        df["ema_cross_down"]
        & ~df["trend_bull"]
        & df["rsi"].between(p.rsi_os, 60)
        & (df["vol_ratio"] > 1.0)
        & adx_ok
    )

    df["signal"] = 0
    df.loc[long_cond, "signal"]  =  1
    df.loc[short_cond, "signal"] = -1

    # SL / TP levels
    df["sl_price"] = np.where(
        df["signal"] ==  1, df["close"] - p.atr_sl_mult * df["atr"],
        np.where(
            df["signal"] == -1, df["close"] + p.atr_sl_mult * df["atr"],
            np.nan,
        ),
    )
    df["tp_price"] = np.where(
        df["signal"] ==  1, df["close"] + p.atr_tp_mult * df["atr"],
        np.where(
            df["signal"] == -1, df["close"] - p.atr_tp_mult * df["atr"],
            np.nan,
        ),
    )

    return df[["signal", "sl_price", "tp_price", "atr", "close"]]
