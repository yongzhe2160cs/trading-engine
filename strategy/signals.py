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

    # ── ADX trend filter ──────────────────────────────────────────────
    adx_ok = (
        (df["adx"] > p.adx_threshold)
        if getattr(p, "adx_filter", False) and "adx" in df.columns
        else pd.Series(True, index=df.index)
    )

    # ── RSI regime adaptation ─────────────────────────────────────────
    # In strongly trending markets (ADX > threshold * strong_mult), relax
    # the RSI overbought/oversold bounds to avoid filtering out trend entries.
    rsi_ob_trending = getattr(p, "rsi_ob_trending", p.rsi_ob)
    rsi_os_trending = getattr(p, "rsi_os_trending", p.rsi_os)
    strong_mult     = getattr(p, "adx_strong_mult", 1.5)
    if "adx" in df.columns and rsi_ob_trending != p.rsi_ob:
        strong_trend = df["adx"] > p.adx_threshold * strong_mult
        rsi_ob_eff   = strong_trend.map({True: rsi_ob_trending, False: p.rsi_ob})
        rsi_os_eff   = strong_trend.map({True: rsi_os_trending, False: p.rsi_os})
    else:
        rsi_ob_eff   = pd.Series(p.rsi_ob,  index=df.index)
        rsi_os_eff   = pd.Series(p.rsi_os,  index=df.index)

    # ── Volatility percentile filter ──────────────────────────────────
    # Block entries when current ATR/price is in the top (1 - vol_filter_pct)
    # of the rolling distribution — prevents entering in spike-volatility.
    if getattr(p, "vol_filter", False) and "atr_pct_rank" in df.columns:
        pct     = getattr(p, "vol_filter_pct", 0.80)
        vol_ok  = df["atr_pct_rank"] <= pct
    else:
        vol_ok  = pd.Series(True, index=df.index)

    long_cond = (
        df["ema_cross_up"]
        & df["trend_bull"]
        & (df["rsi"] >= 40) & (df["rsi"] <= rsi_ob_eff)
        & (df["vol_ratio"] > 1.0)
        & adx_ok
        & vol_ok
    )
    short_cond = (
        df["ema_cross_down"]
        & ~df["trend_bull"]
        & (df["rsi"] >= rsi_os_eff) & (df["rsi"] <= 60)
        & (df["vol_ratio"] > 1.0)
        & adx_ok
        & vol_ok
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
