"""
Fear & Greed sentiment overlay for the TSMOM book.

`analysis.crypto_alpha_research` found that the Alternative.me Fear & Greed index
is the ONE crypto-specific signal of the five tested that clears the HAC bar:
its level / expanding-z **positively** predicts forward returns (SOL 7d t=4.30
p<0.0001, r²=5.4%; ETH t≈2.1–2.3; BTC not significant). The sign matters: high
greed → higher forward returns, extreme fear → lower — i.e. F&G behaves as a
slow sentiment-**momentum** signal, *refuting* the textbook contrarian story but
confirming a trend-persistence effect that is aligned with TSMOM.

This module turns F&G into a leak-free exposure overlay on the vol-targeted TSMOM
position. Two economically-distinct modes:

  * "tilt": trade the predictor directly — add a signed exposure proportional to
    the causal F&G z-score (greed → long tilt, fear → short tilt), capped at the
    leverage limit. This is the canonical way to express a *directional* return
    predictor on top of an existing book.

  * "scale": use F&G to *modulate* the TSMOM position — boost exposure when
    sentiment confirms the held momentum direction (greed while long / fear while
    short) and cut it when they conflict. multiplier =
    clip(1 + strength * z * sign(direction), floor, ceil).

LEAK-FREENESS: the overlay at bar t uses only the expanding (causal) z-score of
F&G through bar t — the same information set the TSMOM position at bar t already
uses. F&G is a once-daily index published at/before the start of each UTC day, so
its value is known well before the close the position is decided on. Both the
overlay and the TSMOM position are applied to the t→t+1 return, so no look-ahead
is introduced (verified by a truncation-invariance test). On a daily-rebalance
book the overlay is held on the same grid as the position, adding no intra-day
churn.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from strategy.tsmom import (TsmomParams, tsmom_signals, funding_drag)


def fng_zscore(fng: pd.Series, min_periods: int = 90) -> pd.Series:
    """Causal expanding z-score of the daily Fear & Greed index (0–100). Uses only
    past+present observations, so z[t] is known at bar t. ``min_periods`` ~ a
    quarter of daily prints before the score is defined."""
    s = fng.astype(float)
    mean = s.expanding(min_periods=min_periods).mean()
    std = s.expanding(min_periods=min_periods).std(ddof=0)
    return ((s - mean) / std.replace(0.0, np.nan)).fillna(0.0)


def _aligned_z(fng: pd.Series, index: pd.DatetimeIndex,
               min_periods: int = 90) -> pd.Series:
    """F&G z-score reindexed onto an asset's bar grid (forward-filled — a daily
    F&G print is valid until the next one) and computed causally. The z-score is
    formed on the native DAILY series first, then forward-filled to the bar grid,
    so the expanding moments are not distorted by the intraday up-sampling."""
    z_daily = fng_zscore(fng, min_periods)
    if isinstance(z_daily.index, pd.DatetimeIndex) and z_daily.index.tz is None:
        z_daily.index = z_daily.index.tz_localize("UTC")
    return z_daily.reindex(index, method="ffill").fillna(0.0)


def tsmom_position_sentiment(df: pd.DataFrame, fng: pd.Series,
                             params: TsmomParams | None = None, mode: str = "tilt",
                             strength: float = 0.25, floor: float = 0.5,
                             ceil: float = 1.5) -> pd.DataFrame:
    """TSMOM signal frame with the F&G sentiment overlay applied to ``position``.

    ``tilt`` adds ``strength * z`` (scaled by the vol-target weight) to the signed
    position and re-caps at the leverage limit. ``scale`` multiplies the position
    by clip(1 + strength * z * sign(direction), floor, ceil). ``none`` is the
    untouched baseline. The overlay is held on the rebalance grid so it introduces
    no extra turnover within a holding period."""
    p = params or TsmomParams()
    sig = tsmom_signals(df, p)
    pos = sig["position"].copy()
    z = _aligned_z(fng, df.index)

    if mode == "tilt":
        tilt = strength * z * sig["weight"].clip(upper=p.max_leverage)
        pos = (pos + tilt).clip(lower=-p.max_leverage, upper=p.max_leverage)
    elif mode == "scale":
        mult = (1.0 + strength * z * np.sign(sig["direction"])).clip(floor, ceil)
        pos = pos * mult

    if p.rebalance > 1:
        grid = (np.arange(len(pos)) % p.rebalance) == 0
        pos = pos.where(grid).ffill().fillna(0.0)

    sig = sig.copy()
    sig["position"] = pos
    return sig


def tsmom_net_returns_sentiment(df: pd.DataFrame, fng: pd.Series,
                                params: TsmomParams | None = None, mode: str = "tilt",
                                fee_bps: float = 5.5, slippage_bps: float = 5.0,
                                funding_bps: float = 0.0, strength: float = 0.25,
                                floor: float = 0.5, ceil: float = 1.5) -> pd.Series:
    """Per-bar net return of a single-asset TSMOM book WITH the F&G overlay.
    Mirrors strategy.tsmom.tsmom_net_returns exactly (same cost model) but with the
    sentiment-adjusted position, so baseline-vs-overlay is apples-to-apples.
    ``mode='none'`` reproduces the baseline series bit-for-bit."""
    p = params or TsmomParams()
    if mode == "none":
        from strategy.tsmom import tsmom_net_returns
        return tsmom_net_returns(df, p, fee_bps, slippage_bps, funding_bps)

    sig = tsmom_position_sentiment(df, fng, p, mode, strength, floor, ceil)
    close = df["close"].astype(float)
    fwd_ret = close.shift(-1) / close - 1.0
    pos = sig["position"]
    gross = pos * fwd_ret
    cost_rate = (fee_bps + slippage_bps) / 10_000.0
    turnover = pos.diff().abs().fillna(pos.abs())
    funding = funding_drag(df.index, pos, funding_bps)
    return (gross - turnover * cost_rate - funding).fillna(0.0)
