"""
Tests for strategy.iv_overlay — the DVOL implied-vol overlay on TSMOM.

The properties that matter for a deployable overlay:
  * LEAK-FREE: the overlay at bar t uses only DVOL through bar t, so truncating
    the series cannot change historical overlay positions (truncation invariance).
  * mode='none' reproduces the baseline tsmom_net_returns bit-for-bit.
  * 'derisk' shrinks exposure when implied vol is in a high regime.
  * the overlay respects the rebalance grid (no hourly churn reintroduced).
"""
import numpy as np
import pandas as pd
import pytest

from strategy.tsmom import TsmomParams, tsmom_net_returns
from strategy.iv_overlay import (
    dvol_zscore, iv_multiplier, tsmom_position_iv, tsmom_net_returns_iv,
)


def _series(n=1500, seed=0):
    """A synthetic hourly OHLCV frame plus a co-indexed DVOL series."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2022-01-01", periods=n, freq="1h", tz="UTC")
    ret = rng.normal(0.0002, 0.01, n)
    close = 100 * np.exp(np.cumsum(ret))
    df = pd.DataFrame({"open": close, "high": close * 1.001,
                       "low": close * 0.999, "close": close, "volume": 1.0},
                      index=idx)
    # DVOL: a mean-reverting vol index with occasional spikes
    dvol = 60 + 10 * rng.standard_normal(n).cumsum() / np.sqrt(n)
    dvol = pd.Series(np.clip(dvol, 20, 150), index=idx, name="dvol_close")
    return df, dvol


P = TsmomParams(lookback=168, vol_window=168, rebalance=24, max_leverage=2.0)


# ── leak-freeness ────────────────────────────────────────────────────────────

def test_dvol_zscore_is_causal_truncation_invariant():
    _, dvol = _series()
    full = dvol_zscore(dvol)
    cut = len(dvol) - 200
    trunc = dvol_zscore(dvol.iloc[:cut])
    # Expanding z-score: the first `cut` values must be identical whether or not
    # the later data exists. (Any look-ahead would change them.)
    pd.testing.assert_series_equal(full.iloc[:cut], trunc, check_freq=False)


def test_overlay_position_truncation_invariant():
    df, dvol = _series()
    full = tsmom_position_iv(df, dvol, P, mode="derisk")["position"]
    cut = len(df) - 200
    trunc = tsmom_position_iv(df.iloc[:cut], dvol.iloc[:cut], P, mode="derisk")["position"]
    # Historical overlaid positions must not move when future bars are added.
    pd.testing.assert_series_equal(full.iloc[:cut], trunc.iloc[:cut],
                                   check_freq=False)


# ── baseline equivalence ─────────────────────────────────────────────────────

def test_mode_none_equals_baseline():
    df, dvol = _series()
    base = tsmom_net_returns(df, P, fee_bps=5.5, slippage_bps=5.0, funding_bps=1.0)
    none = tsmom_net_returns_iv(df, dvol, P, mode="none", fee_bps=5.5,
                                slippage_bps=5.0, funding_bps=1.0)
    pd.testing.assert_series_equal(base, none, check_names=False)


# ── economic behaviour ───────────────────────────────────────────────────────

def test_derisk_shrinks_exposure_when_iv_high():
    df, dvol = _series()
    # Force a high-IV tail: push the last third of DVOL far above its history.
    dvol2 = dvol.copy()
    dvol2.iloc[-500:] = 200.0
    base = tsmom_position_iv(df, dvol2, P, mode="none")["position"].abs()
    der = tsmom_position_iv(df, dvol2, P, mode="derisk", strength=0.5)["position"].abs()
    # Over the high-IV tail, derisk exposure should be <= baseline on average.
    assert der.iloc[-400:].mean() < base.iloc[-400:].mean()


def test_iv_multiplier_bounded():
    _, dvol = _series()
    idx = dvol.index
    m = iv_multiplier(dvol, idx, mode="derisk", strength=2.0, floor=0.4, ceil=1.5)
    assert m.min() >= 0.4 - 1e-9
    assert m.max() <= 1.5 + 1e-9


def test_overlay_respects_rebalance_grid():
    df, dvol = _series()
    pos = tsmom_position_iv(df, dvol, P, mode="derisk")["position"]
    # Position should only change on the rebalance grid (every 24 bars) after
    # warmup — count distinct change points and assert they align to the grid.
    changed = pos.diff().abs() > 1e-12
    change_bars = np.flatnonzero(changed.to_numpy())
    # all changes land on a 24-bar boundary
    assert all(b % P.rebalance == 0 for b in change_bars)


def test_tilt_mode_stays_within_leverage_cap():
    df, dvol = _series()
    pos = tsmom_position_iv(df, dvol, P, mode="tilt", tilt_strength=0.5)["position"]
    assert pos.abs().max() <= P.max_leverage + 1e-9
