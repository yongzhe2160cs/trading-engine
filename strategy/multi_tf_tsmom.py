"""
Multi-timeframe TSMOM signal combination.

The single-timeframe TSMOM (``strategy.tsmom``) keys off the sign of one trailing
return measured on 1h bars. This module asks a different question: if you measure
the *same* time-series-momentum signal at several timeframes (1h, 4h, daily,
weekly) and combine the votes, does the ensemble produce a better risk-adjusted
return — higher Sharpe, shallower drawdown — than any single timeframe?

Three combination rules are provided, all reducing several per-timeframe
*direction* votes (each in [-1, +1]) to one combined conviction in [-1, +1]:

  * equal-weight   — plain mean of the per-TF directions.
  * vol-weighted   — inverse-vol weighted mean: a timeframe whose realised vol is
                     lower (its momentum estimate is steadier) gets more weight.
  * majority-vote  — sign of the sum of the per-TF *signs*; an unweighted 2-of-3
                     / 3-of-4 majority, flat on a tie.

Plus an *agreement filter*: take a base signal but trade only when a chosen set
of timeframes all agree on direction (the "all 3 agree" gate) — a test of
whether cross-timeframe confirmation filters out losing trades.

LEAK-FREENESS (the whole game here)
-----------------------------------
A higher-timeframe (HTF) bar's signal must not be visible on the 1h grid until
that HTF bar has fully closed. We resample with ``closed="left", label="right"``
so each HTF bar is *labelled by its right edge* — the exact instant its close is
final and known. The HTF direction series is then reindexed onto the 1h grid with
a forward-fill (``method="ffill"``: at 1h time t use the most recent HTF value
whose right-edge label is <= t) and shifted one further 1h bar as a conservative
safety margin. So every HTF vote applied at 1h bar t was decided strictly before
t — guaranteed causal. Positions are sized on the 1h *execution* grid exactly as
single-TF TSMOM (inverse-vol target, leverage cap, rebalance throttle), so the
ONLY thing that differs between every config compared here is the direction
series — a clean isolation of the signal-combination effect.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
import pandas as pd

from strategy.tsmom import TsmomParams, tsmom_signals, realised_vol, funding_drag


# ── timeframe registry ──────────────────────────────────────────────────────
# pandas resample rule + bars-per-year (for annualising that TF's realised vol).
# Default per-TF lookback / vol-window are in *that TF's bars*; the ladder of
# real horizons (1h: short … 1W: long) is the point of multi-timeframe momentum.
@dataclass(frozen=True)
class TFSpec:
    """Spec for one timeframe in the multi-timeframe TSMOM ladder.

    Each entry pairs a pandas resample rule with the constants needed to run
    TSMOM on that timeframe. Lookback and vol-window are expressed in *that
    timeframe's* bars, so the ladder (1h short … 1W long) spans a range of real
    momentum horizons.

    Attributes:
        rule: pandas resample rule (``""`` = native 1h grid, no resample).
        bars_per_year: Bars per year on this timeframe, for annualising vol.
        lookback: Momentum trailing-return window, in this timeframe's bars.
        vol_window: Realised-vol estimation window, in this timeframe's bars.
    """
    rule: str            # pandas resample rule
    bars_per_year: int   # for annualising realised vol on this TF
    lookback: int        # momentum trailing-return window, in this TF's bars
    vol_window: int      # realised-vol window, in this TF's bars


# 1h is the native/execution grid (rule "" = no resample).
DEFAULT_TF_SPECS: dict[str, TFSpec] = {
    "1h": TFSpec("", 24 * 365, lookback=90, vol_window=90),
    "4h": TFSpec("4h", 6 * 365, lookback=90, vol_window=90),
    "1D": TFSpec("1D", 365, lookback=90, vol_window=90),
    "1W": TFSpec("1W", 52, lookback=26, vol_window=26),
}

# The three higher timeframes whose mutual agreement the "all 3 agree" filter tests.
DEFAULT_AGREEMENT_TFS = ("4h", "1D", "1W")


def resample_ohlcv(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    """
    Resample a 1h OHLCV frame to a coarser timeframe.

    Uses ``closed="left", label="right"`` so each coarse bar aggregates the
    half-open interval [t, t+rule) and is *labelled by its right edge* — the
    moment its close becomes known. That labelling is what makes the downstream
    reindex onto the 1h grid leak-free. open=first, high=max, low=min,
    close=last, volume=sum (standard OHLCV aggregation). Trailing partial bars
    are kept (their right-edge label sits in the future, so they never map back
    onto the in-sample 1h grid — harmless).
    """
    if not rule:  # native timeframe, no resampling
        return df
    agg = {"open": "first", "high": "max", "low": "min",
           "close": "last", "volume": "sum"}
    cols = [c for c in agg if c in df.columns]
    out = df[cols].resample(rule, closed="left", label="right").agg(
        {c: agg[c] for c in cols})
    return out.dropna(how="any")


def tf_signal_on_1h_grid(df_1h: pd.DataFrame, spec: TFSpec,
                         grid: pd.DatetimeIndex | None = None,
                         target_vol: float = 0.20) -> pd.DataFrame:
    """
    Compute a timeframe's TSMOM direction (and annualised realised vol) and map
    it leak-free onto the 1h execution grid.

    Returns a DataFrame indexed by ``grid`` (defaults to df_1h.index) with:
        direction : the TF's momentum conviction in [-1, +1], known strictly
                    before the bar it is stamped on (see module docstring).
        vol       : that TF's annualised realised vol, on the same grid — used by
                    the vol-weighted combiner.
    """
    if grid is None:
        grid = df_1h.index
    htf = resample_ohlcv(df_1h, spec.rule)
    p = TsmomParams(lookback=spec.lookback, vol_window=spec.vol_window,
                    target_vol=target_vol, bars_per_year=spec.bars_per_year,
                    rebalance=1)
    sig = tsmom_signals(htf, p)

    if not spec.rule:  # native 1h: direction already on grid, native timing
        direction = sig["direction"].reindex(grid)
        vol = sig["vol"].reindex(grid)
    else:
        # Reindex by right-edge label (= availability time) with ffill, then a
        # one-bar safety shift: htf value at grid t was decided strictly before t.
        direction = sig["direction"].reindex(grid, method="ffill").shift(1)
        vol = sig["vol"].reindex(grid, method="ffill").shift(1)
    return pd.DataFrame({"direction": direction, "vol": vol}, index=grid)


def multi_tf_signals(df_1h: pd.DataFrame,
                     tf_specs: dict[str, TFSpec] | None = None,
                     target_vol: float = 0.20) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Per-timeframe directions and vols, all aligned on the 1h grid.

    Returns ``(directions, vols)`` — two DataFrames whose columns are the
    timeframe keys and whose index is df_1h.index. Each column is leak-free
    (see ``tf_signal_on_1h_grid``).
    """
    specs = tf_specs or DEFAULT_TF_SPECS
    grid = df_1h.index
    dirs, vols = {}, {}
    for tf, spec in specs.items():
        sig = tf_signal_on_1h_grid(df_1h, spec, grid, target_vol)
        dirs[tf] = sig["direction"]
        vols[tf] = sig["vol"]
    return pd.DataFrame(dirs, index=grid), pd.DataFrame(vols, index=grid)


# ── combination rules ───────────────────────────────────────────────────────
def combine_directions(directions: pd.DataFrame, vols: pd.DataFrame,
                       method: str, columns: tuple[str, ...] | None = None,
                       require_all: bool = True) -> pd.Series:
    """
    Reduce several per-timeframe direction votes to one combined conviction in
    [-1, +1] on the shared (1h) index.

    method:
      "equal"     mean of the per-TF directions.
      "vol"       inverse-vol weighted mean (steadier/lower-vol TF weighted up).
      "majority"  sign of the sum of per-TF signs (unweighted majority, 0 on tie).

    ``columns`` restricts to a subset of timeframes (default: all). With
    ``require_all`` (default) a bar is flat (0) until *every* selected timeframe
    has a finite vote — so the ensemble only trades once its slowest leg has
    warmed up, and all configs can be compared on a common, fully-warmed window.
    """
    cols = list(columns) if columns else list(directions.columns)
    D = directions[cols]
    valid = D.notna().all(axis=1) if require_all else D.notna().any(axis=1)

    if method == "equal":
        combined = D.mean(axis=1, skipna=not require_all)
    elif method == "vol":
        V = vols[cols]
        w = 1.0 / V.replace(0.0, np.nan)
        num = (D * w).sum(axis=1, skipna=True)
        den = w.where(D.notna()).sum(axis=1, skipna=True)
        combined = num / den.replace(0.0, np.nan)
    elif method == "majority":
        S = np.sign(D)
        combined = np.sign(S.sum(axis=1, skipna=True))
    else:
        raise ValueError(f"unknown combination method: {method!r}")

    return combined.where(valid, 0.0).fillna(0.0)


def agreement_filter(directions: pd.DataFrame, base: pd.Series,
                     columns: tuple[str, ...] | None = None) -> pd.Series:
    """
    Gate a base conviction series to 0 unless every timeframe in ``columns``
    agrees on a non-zero direction (all strictly long, or all strictly short).
    Tests whether cross-timeframe confirmation filters out losing trades.
    """
    cols = list(columns) if columns else list(directions.columns)
    S = np.sign(directions[cols])
    all_long = (S > 0).all(axis=1)
    all_short = (S < 0).all(axis=1)
    gate = (all_long | all_short)
    return base.where(gate, 0.0).fillna(0.0)


# ── sizing & returns (identical machinery for every config) ──────────────────
@dataclass
class SizingParams:
    """Position sizing on the 1h execution grid — mirrors the deployable
    single-TF TSMOM config so the only difference between compared strategies is
    the direction series."""
    vol_window: int = 336        # 1h realised-vol window (14 days).
    target_vol: float = 0.20
    max_leverage: float = 1.0
    rebalance: int = 24          # daily rebalance on 1h data.
    bars_per_year: int = 24 * 365


def size_position(df_1h: pd.DataFrame, direction: pd.Series,
                  sizing: SizingParams) -> pd.Series:
    """Turn a combined direction in [-1, +1] into a signed, vol-targeted,
    leverage-capped, rebalance-throttled position on the 1h grid — the exact
    sizing pipeline of ``strategy.tsmom.tsmom_signals``."""
    close = df_1h["close"].astype(float)
    vol = realised_vol(close, sizing.vol_window, sizing.bars_per_year)
    weight = (sizing.target_vol / vol).clip(upper=sizing.max_leverage)
    weight = weight.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    position = direction.reindex(close.index).fillna(0.0) * weight

    if sizing.rebalance > 1:
        keep = (np.arange(len(position)) % sizing.rebalance) == 0
        position = position.where(keep).ffill().fillna(0.0)

    position.iloc[:sizing.vol_window] = 0.0  # vol warmup
    return position


def net_returns(df_1h: pd.DataFrame, direction: pd.Series,
                sizing: SizingParams, fee_bps: float = 5.5,
                slippage_bps: float = 5.0, funding_bps: float = 0.0) -> pd.Series:
    """Per-bar net return of a TSMOM book driven by ``direction``: position
    earns the next-bar close-to-close return; transaction cost charged on
    turnover; funding charged on |position| each settlement. Leak-free: position
    decided at close of t earns over t -> t+1."""
    close = df_1h["close"].astype(float)
    pos = size_position(df_1h, direction, sizing)
    fwd_ret = close.shift(-1) / close - 1.0
    gross = pos * fwd_ret
    cost_rate = (fee_bps + slippage_bps) / 10_000.0
    turnover = pos.diff().abs().fillna(pos.abs())
    funding = funding_drag(df_1h.index, pos, funding_bps)
    return (gross - turnover * cost_rate - funding).fillna(0.0)


# ── one-call builder for all configs ─────────────────────────────────────────
def build_config_returns(df_1h: pd.DataFrame,
                         tf_specs: dict[str, TFSpec] | None = None,
                         sizing: SizingParams | None = None,
                         agreement_tfs: tuple[str, ...] = DEFAULT_AGREEMENT_TFS,
                         fee_bps: float = 5.5, slippage_bps: float = 5.0,
                         funding_bps: float = 0.0) -> dict[str, pd.Series]:
    """
    Build the full slate of single-asset net-return series to compare:

      single-TF legs : "1h", "4h", "1D", "1W"  (each executed identically)
      ensembles      : "equal", "vol", "majority"  (over all timeframes)
      filters        : "agree_all3"   (equal-weight, gated on the 3 higher TFs)
                       "equal_no_filter" alias of "equal" for the paired read

    Returns a dict mapping config-name -> per-bar net return series (1h grid).
    """
    specs = tf_specs or DEFAULT_TF_SPECS
    sz = sizing or SizingParams()
    directions, vols = multi_tf_signals(df_1h, specs, sz.target_vol)

    def _net(direction):
        return net_returns(df_1h, direction, sz, fee_bps, slippage_bps, funding_bps)

    out: dict[str, pd.Series] = {}
    # single timeframes
    for tf in specs:
        out[tf] = _net(directions[tf].fillna(0.0))
    # ensembles
    equal = combine_directions(directions, vols, "equal")
    out["equal"] = _net(equal)
    out["vol"] = _net(combine_directions(directions, vols, "vol"))
    out["majority"] = _net(combine_directions(directions, vols, "majority"))
    # agreement filter on the equal-weight base
    out["agree_all3"] = _net(agreement_filter(directions, equal, agreement_tfs))
    return out
