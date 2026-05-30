"""
Implied-volatility (DVOL) overlay for the TSMOM book.

`analysis.signal_research` found the ONE alt-data signal with genuine,
look-ahead-free predictive power on next-day crypto returns: Deribit's DVOL
implied-volatility index (robust on BTC — dvol change/level z-score HAC t≈2.5–2.9,
p<0.02; directionally identical but weaker on ETH). Funding-as-sentiment and the
on-chain metrics (MVRV, exchange flow) did NOT survive the HAC test once the
on-chain look-ahead was removed.

This module turns DVOL into a leak-free exposure overlay for the vol-targeted
TSMOM position. Two economically-distinct modes:

  * "derisk" (volatility-managed, Moreira-Muir 2017): scale exposure DOWN when
    implied vol is in a high regime and UP when calm. TSMOM already vol-targets on
    *realised* vol; this adds the *forward-looking* options-market view on top —
    the market's own estimate of coming turbulence, available before realised vol
    moves.  multiplier = clip(1 - strength * z, floor, ceil).

  * "tilt": add a small directional tilt in the direction the research found DVOL
    predicts (a high-DVOL-z "fear → next-day bounce" long tilt). Counter-trend and
    BTC-specific, offered as a measured option, not the default.

LEAK-FREENESS: the overlay multiplier at bar t is a function of the expanding
(causal) z-score of DVOL through bar t only — exactly the same information set the
TSMOM position at bar t already uses. Both are applied to the t→t+1 return, so the
overlay introduces no look-ahead (verified by a truncation-invariance test).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from strategy.tsmom import (TsmomParams, tsmom_signals, funding_drag,
                            realised_vol)


def dvol_zscore(dvol_close: pd.Series, min_periods: int = 24 * 30) -> pd.Series:
    """Causal expanding z-score of the hourly DVOL index. Uses only past+present
    observations (expanding mean/std), so z[t] is known at bar t."""
    s = dvol_close.astype(float)
    mean = s.expanding(min_periods=min_periods).mean()
    std = s.expanding(min_periods=min_periods).std(ddof=0)
    return ((s - mean) / std.replace(0.0, np.nan)).fillna(0.0)


def iv_multiplier(dvol_close: pd.Series, index: pd.DatetimeIndex,
                  mode: str = "derisk", strength: float = 0.5,
                  floor: float = 0.4, ceil: float = 1.5,
                  min_periods: int = 24 * 30) -> pd.Series:
    """Per-bar exposure multiplier aligned to ``index`` (the asset's bar grid).

    DVOL is reindexed onto the asset's bars and forward-filled (a DVOL print is
    valid until the next one); the z-score is computed causally. ``derisk`` mode
    returns a multiplier in [floor, ceil] that shrinks as DVOL rises. ``tilt`` mode
    is handled by ``iv_direction_tilt`` instead — here it returns all-ones so the
    position is unchanged (the tilt is additive, not multiplicative)."""
    z = dvol_zscore(dvol_close, min_periods)
    z = z.reindex(index, method="ffill").fillna(0.0)
    if mode == "derisk":
        return (1.0 - strength * z).clip(lower=floor, upper=ceil)
    return pd.Series(1.0, index=index)


def iv_direction_tilt(dvol_close: pd.Series, index: pd.DatetimeIndex,
                      strength: float = 0.25, min_periods: int = 24 * 30) -> pd.Series:
    """Additive directional tilt aligned to ``index``: strength * DVOL-z, the
    empirical "fear → next-day bounce" long bias the research found. Returns a
    signed exposure to ADD to the TSMOM position (caller clips the total)."""
    z = dvol_zscore(dvol_close, min_periods).reindex(index, method="ffill").fillna(0.0)
    return strength * z


def tsmom_position_iv(df: pd.DataFrame, dvol_close: pd.Series,
                      params: TsmomParams | None = None, mode: str = "derisk",
                      strength: float = 0.5, floor: float = 0.4, ceil: float = 1.5,
                      tilt_strength: float = 0.25) -> pd.DataFrame:
    """TSMOM signal frame with the DVOL overlay applied to ``position``.

    ``derisk`` multiplies the position by the IV multiplier; ``tilt`` adds the IV
    directional tilt (re-capped at the leverage limit). ``none`` is the untouched
    baseline. The overlay respects the rebalance grid: it is applied to the already
    forward-filled (daily-held) TSMOM position, so it only changes on rebalance
    bars too — no extra turnover within the holding period beyond DVOL's own drift,
    which is itself only sampled at the held cadence."""
    p = params or TsmomParams()
    sig = tsmom_signals(df, p)
    pos = sig["position"].copy()

    if mode == "derisk":
        mult = iv_multiplier(dvol_close, df.index, "derisk", strength, floor, ceil)
        pos = pos * mult
    elif mode == "tilt":
        tilt = iv_direction_tilt(dvol_close, df.index, tilt_strength)
        # add tilt only where TSMOM holds a view; re-cap at leverage limit
        pos = (pos + tilt * sig["weight"].clip(upper=p.max_leverage)).clip(
            lower=-p.max_leverage, upper=p.max_leverage)
    # On non-rebalance bars TSMOM holds; keep the overlay on the same held grid so
    # we don't reintroduce hourly churn the rebalance throttle was built to remove.
    if p.rebalance > 1:
        grid = (np.arange(len(pos)) % p.rebalance) == 0
        pos = pos.where(grid).ffill().fillna(0.0)

    sig = sig.copy()
    sig["position"] = pos
    return sig


def tsmom_net_returns_iv(df: pd.DataFrame, dvol_close: pd.Series,
                         params: TsmomParams | None = None, mode: str = "derisk",
                         fee_bps: float = 5.5, slippage_bps: float = 5.0,
                         funding_bps: float = 0.0, strength: float = 0.5,
                         floor: float = 0.4, ceil: float = 1.5,
                         tilt_strength: float = 0.25) -> pd.Series:
    """Per-bar net return of a single-asset TSMOM book WITH the DVOL overlay.
    Mirrors strategy.tsmom.tsmom_net_returns exactly (same cost model) but with
    the IV-adjusted position, so baseline-vs-overlay is an apples-to-apples diff.
    ``mode='none'`` reproduces the baseline series bit-for-bit."""
    p = params or TsmomParams()
    if mode == "none":
        from strategy.tsmom import tsmom_net_returns
        return tsmom_net_returns(df, p, fee_bps, slippage_bps, funding_bps)

    sig = tsmom_position_iv(df, dvol_close, p, mode, strength, floor, ceil, tilt_strength)
    close = df["close"].astype(float)
    fwd_ret = close.shift(-1) / close - 1.0
    pos = sig["position"]
    gross = pos * fwd_ret
    cost_rate = (fee_bps + slippage_bps) / 10_000.0
    turnover = pos.diff().abs().fillna(pos.abs())
    funding = funding_drag(df.index, pos, funding_bps)
    return (gross - turnover * cost_rate - funding).fillna(0.0)
