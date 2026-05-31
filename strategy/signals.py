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
    strong_mult = getattr(p, "adx_strong_mult", 1.5)
    if "adx" in df.columns and rsi_ob_trending != p.rsi_ob:
        strong_trend = df["adx"] > p.adx_threshold * strong_mult
        rsi_ob_eff = strong_trend.map({True: rsi_ob_trending, False: p.rsi_ob})
        rsi_os_eff = strong_trend.map({True: rsi_os_trending, False: p.rsi_os})
    else:
        rsi_ob_eff = pd.Series(p.rsi_ob, index=df.index)
        rsi_os_eff = pd.Series(p.rsi_os, index=df.index)

    # ── Volatility percentile filter ──────────────────────────────────
    # Block entries when current ATR/price is in the top (1 - vol_filter_pct)
    # of the rolling distribution — prevents entering in spike-volatility.
    if getattr(p, "vol_filter", False) and "atr_pct_rank" in df.columns:
        pct = getattr(p, "vol_filter_pct", 0.80)
        vol_ok = df["atr_pct_rank"] <= pct
    else:
        vol_ok = pd.Series(True, index=df.index)

    # ── Trend consensus regime filter ────────────────────────────────────
    if getattr(p, "regime_filter", False):
        long_regime = df.get("regime_bull", pd.Series(True, index=df.index))
        short_regime = df.get("regime_bear", pd.Series(True, index=df.index))
    else:
        long_regime = pd.Series(True, index=df.index)
        short_regime = pd.Series(True, index=df.index)

    # ── Per-bar adaptive SL/TP multipliers (needed by the edge filter too) ─
    if getattr(p, "atr_sl_adaptive", False) and "atr_pct_rank" in df.columns:
        # Vectorized equivalent of adaptive_sl_mult applied per row: a step
        # function on the vol-percentile rank. NaN ranks fall through to the
        # default atr_sl_mult (NaN comparisons are False), matching the scalar
        # helper exactly while avoiding a 47k-row Python .apply.
        vr = df["atr_pct_rank"]
        lo_pct = getattr(p, "atr_sl_lo_pct", 0.33)
        hi_pct = getattr(p, "atr_sl_hi_pct", 0.67)
        lo_mult = getattr(p, "atr_sl_lo_mult", 1.5)
        hi_mult = getattr(p, "atr_sl_hi_mult", 2.5)
        sl_mults = pd.Series(p.atr_sl_mult, index=df.index, dtype=float)
        sl_mults = sl_mults.mask(vr < lo_pct, lo_mult).mask(vr > hi_pct, hi_mult)
        tp_mults = sl_mults * (p.atr_tp_mult / p.atr_sl_mult)
    else:
        sl_mults = pd.Series(p.atr_sl_mult, index=df.index)
        tp_mults = pd.Series(p.atr_tp_mult, index=df.index)

    # ── Minimum net-edge filter ───────────────────────────────────────────
    # Reject entries whose take-profit move (gross %) is too small relative to
    # estimated round-trip trading cost — those trades cannot beat fees.
    if getattr(p, "min_edge_filter", False):
        tp_move_pct = tp_mults * df["atr"] / df["close"]
        cost_pct = getattr(p, "est_round_trip_cost_bps", 12.0) / 10_000
        edge_ok = tp_move_pct >= getattr(p, "min_edge_cost_mult", 6.0) * cost_pct
    else:
        edge_ok = pd.Series(True, index=df.index)

    # ── Entry trigger: crossover event vs. trend-state participation ──────
    # "state" enters on any bar the trend regime holds (the engine only holds
    # one position per symbol, so this re-enters after a stop-out while the
    # trend persists rather than waiting for the next fresh crossover).
    if getattr(p, "entry_mode", "cross") == "state":
        long_trigger = df["ema_bull"]
        short_trigger = ~df["ema_bull"]
    else:
        long_trigger = df["ema_cross_up"]
        short_trigger = df["ema_cross_down"]

    long_cond = (
        long_trigger
        & df["trend_bull"]
        & (df["rsi"] >= 40)
        & (df["rsi"] <= rsi_ob_eff)
        & (df["vol_ratio"] > 1.0)
        & adx_ok
        & vol_ok
        & edge_ok
        & long_regime
    )
    short_cond = (
        short_trigger
        & ~df["trend_bull"]
        & (df["rsi"] >= rsi_os_eff)
        & (df["rsi"] <= 60)
        & (df["vol_ratio"] > 1.0)
        & adx_ok
        & vol_ok
        & edge_ok
        & short_regime
    )

    # ── Directional bias ──────────────────────────────────────────────────
    if getattr(p, "long_only", False):
        short_cond = short_cond & False
    if getattr(p, "short_only", False):
        long_cond = long_cond & False

    df["signal"] = 0
    df.loc[long_cond, "signal"] = 1
    df.loc[short_cond, "signal"] = -1

    # ── SL / TP levels with adaptive ATR multiplier ───────────────────
    # sl_mults / tp_mults were computed above (shared with the edge filter),
    # keeping SL/TP in signals consistent with the backtest engine so the live
    # trader always uses the correct (regime-aware) stop distance.
    df["sl_price"] = np.nan
    df["tp_price"] = np.nan
    longs = df["signal"] == 1
    shorts = df["signal"] == -1
    df.loc[longs, "sl_price"] = df.loc[longs, "close"] - sl_mults[longs] * df.loc[longs, "atr"]
    df.loc[shorts, "sl_price"] = df.loc[shorts, "close"] + sl_mults[shorts] * df.loc[shorts, "atr"]
    df.loc[longs, "tp_price"] = df.loc[longs, "close"] + tp_mults[longs] * df.loc[longs, "atr"]
    df.loc[shorts, "tp_price"] = df.loc[shorts, "close"] - tp_mults[shorts] * df.loc[shorts, "atr"]

    return df[["signal", "sl_price", "tp_price", "atr", "close"]]
