"""
Vectorised indicator calculations on a OHLCV DataFrame.
All functions return a new Series aligned to df.index.
"""
import pandas as pd
import numpy as np


def ema(series: pd.Series, period: int) -> pd.Series:
    """Exponential moving average.

    Args:
        series: Input price (or any) series.
        period: EMA span in bars.

    Returns:
        The EMA, aligned to ``series.index`` (no warmup NaNs; ``adjust=False``).
    """
    return series.ewm(span=period, adjust=False).mean()


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Relative Strength Index (Wilder), computed with EWM-smoothed gains/losses.

    Args:
        close: Close-price series.
        period: Averaging period in bars (default 14).

    Returns:
        RSI in [0, 100], aligned to ``close.index``; the first ``period`` bars
        are NaN during warmup.
    """
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """Average True Range (Wilder) — an absolute-price volatility measure.

    True range is ``max(high-low, |high-prev_close|, |low-prev_close|)``,
    EWM-smoothed over ``period`` bars.

    Args:
        high: High-price series.
        low: Low-price series.
        close: Close-price series (used for the prior close in true range).
        period: Smoothing period in bars (default 14).

    Returns:
        ATR in price units, aligned to the input index.
    """
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    return tr.ewm(com=period - 1, min_periods=period).mean()


def volume_ratio(volume: pd.Series, period: int = 20) -> pd.Series:
    """Current volume / rolling-average volume (> 1 = above average)."""
    return volume / volume.rolling(period).mean()


def adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """
    Average Directional Index (ADX).
    Returns values 0–100; > 25 indicates a trending market.
    """
    prev_high  = high.shift(1)
    prev_low   = low.shift(1)
    prev_close = close.shift(1)

    plus_dm  = (high - prev_high).clip(lower=0)
    minus_dm = (prev_low - low).clip(lower=0)
    # Where both are positive, keep the larger one; zero the other
    both = (plus_dm > 0) & (minus_dm > 0)
    plus_dm  = plus_dm.where(~both | (plus_dm >= minus_dm), 0)
    minus_dm = minus_dm.where(~both | (minus_dm > plus_dm), 0)

    atr_vals = atr(high, low, close, period)
    atr_vals  = atr_vals.replace(0, np.nan)

    di_plus  = 100 * plus_dm.ewm(com=period - 1, min_periods=period).mean() / atr_vals
    di_minus = 100 * minus_dm.ewm(com=period - 1, min_periods=period).mean() / atr_vals

    dx_denom = (di_plus + di_minus).replace(0, np.nan)
    dx       = 100 * (di_plus - di_minus).abs() / dx_denom
    return dx.ewm(com=period - 1, min_periods=period).mean()


def adaptive_sl_mult(vol_rank: float, p) -> float:
    """
    Return the ATR stop multiplier appropriate for the current vol-percentile rank.
    Used by both the backtest engine and generate_signals so live and backtest
    SL distances are always consistent.

    vol_rank : float in [0, 1] — current bar's ATR/price rolling percentile rank
    p        : StrategyParams instance
    """
    if not getattr(p, "atr_sl_adaptive", False) or (vol_rank != vol_rank):  # NaN check
        return p.atr_sl_mult
    lo_pct  = getattr(p, "atr_sl_lo_pct",  0.33)
    hi_pct  = getattr(p, "atr_sl_hi_pct",  0.67)
    lo_mult = getattr(p, "atr_sl_lo_mult",  1.5)
    hi_mult = getattr(p, "atr_sl_hi_mult",  2.5)
    if vol_rank < lo_pct:
        return lo_mult
    if vol_rank > hi_pct:
        return hi_mult
    return p.atr_sl_mult


def htf_trend_ema(df: pd.DataFrame, resample: str = "4h", period: int = 200) -> pd.Series:
    """
    Compute EMA on a resampled (higher) timeframe and forward-fill to the original index.
    Uses the last 1h close within each HTF bar as the HTF close price.
    """
    htf_close = df["close"].resample(resample, label="right", closed="right").last()
    htf_ema = ema(htf_close, period)
    return htf_ema.reindex(df.index, method="ffill")


def add_indicators(df: pd.DataFrame, p) -> pd.DataFrame:
    """
    Enrich an OHLCV DataFrame with all strategy indicators.
    *p* is a StrategyParams instance.
    """
    df = df.copy()
    c = df["close"]
    df["ema_fast"]  = ema(c, p.ema_fast)
    df["ema_slow"]  = ema(c, p.ema_slow)

    # Trend EMA: use real higher-TF if htf_resample is set, otherwise same-TF
    resample = getattr(p, "htf_resample", "")
    if resample:
        df["ema_trend"] = htf_trend_ema(df, resample, p.ema_trend)
    else:
        df["ema_trend"] = ema(c, p.ema_trend)

    df["rsi"]       = rsi(c, p.rsi_period)
    df["atr"]       = atr(df["high"], df["low"], c, p.atr_period)
    df["vol_ratio"] = volume_ratio(df["volume"], p.volume_ma)
    adx_period = getattr(p, "adx_period", 14)
    if getattr(p, "htf_adx", False):
        # Compute ADX on the resampled higher timeframe (smoother than 1h ADX)
        resample_tf = getattr(p, "htf_resample", "4h") or "4h"
        htf_h = df["high"].resample(resample_tf, label="right", closed="right").max()
        htf_l = df["low"].resample(resample_tf, label="right", closed="right").min()
        htf_c = df["close"].resample(resample_tf, label="right", closed="right").last()
        htf_adx_series = adx(htf_h, htf_l, htf_c, adx_period)
        df["adx"] = htf_adx_series.reindex(df.index, method="ffill")
    else:
        df["adx"] = adx(df["high"], df["low"], c, adx_period)

    # Volatility percentile rank (ATR as % of price, rolling percentile)
    # Computed whenever vol_filter OR atr_sl_adaptive is enabled
    need_vol_rank = getattr(p, "vol_filter", False) or getattr(p, "atr_sl_adaptive", False)
    if need_vol_rank:
        lb = getattr(p, "vol_filter_lookback", 200)
        df["atr_pct_rank"] = (df["atr"] / c).rolling(lb).rank(pct=True)

    # Derived crossover signals
    df["ema_bull"]       = (df["ema_fast"] > df["ema_slow"]).astype(bool)
    df["trend_bull"]     = (c > df["ema_trend"]).astype(bool)
    prev_bull            = df["ema_bull"].shift(1).fillna(False).astype(bool)
    df["ema_cross_up"]   = df["ema_bull"] & (~prev_bull)
    df["ema_cross_down"] = (~df["ema_bull"]) & prev_bull

    # Trend consensus regime filter
    if getattr(p, "regime_filter", False):
        lb        = getattr(p, "regime_lookback",  48)
        consensus = getattr(p, "regime_consensus", 0.75)
        pct_above = df["trend_bull"].rolling(lb).mean()
        df["regime_bull"] = (pct_above >= consensus).astype(bool)
        df["regime_bear"] = ((1 - pct_above) >= consensus).astype(bool)

    return df.dropna()
