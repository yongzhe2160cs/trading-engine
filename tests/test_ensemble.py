"""Tests for the principled signal ensemble (``strategy/ensemble.py``).

The guarantees that matter (from ``docs/design_signal_ensemble.md``):
  * backbone-only ensemble == pure TSMOM position, bit-for-bit (regression);
  * an un-validated overlay (DSR ≤ 0.5) is a strict no-op;
  * a directional overlay cannot outvote the backbone (capped at ρ_max);
  * a hard gate zeroes exposure regardless of DSR;
  * a mean-1 modulator does not drift the book's average leverage.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from strategy.ensemble import (
    Component,
    aggregate_directional,
    aggregate_modulating,
    ensemble_position,
    shrinkage,
    sign_agreement,
)
from strategy.tsmom import TsmomParams, tsmom_signals


def _ohlcv(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.standard_normal(n) * 0.01))
    idx = pd.date_range("2023-01-01", periods=n, freq="h")
    return pd.DataFrame(
        {"close": close, "open": close, "high": close, "low": close, "volume": 1.0}, index=idx
    )


def test_shrinkage_endpoints():
    assert shrinkage(0.5) == 0.0
    assert shrinkage(0.4) == 0.0
    assert shrinkage(1.0) == 1.0
    assert shrinkage(0.75) == pytest.approx(0.5)


def test_backbone_only_reproduces_tsmom_position():
    df = _ohlcv()
    sig = tsmom_signals(df, TsmomParams(lookback=720, vol_window=336, rebalance=24))
    pos = ensemble_position(sig, components=[])
    expected = (sig["direction"] * sig["weight"]).fillna(0.0)
    pd.testing.assert_series_equal(pos, expected, check_names=False)


def test_unvalidated_directional_overlay_is_noop():
    df = _ohlcv()
    sig = tsmom_signals(df, TsmomParams(lookback=720, vol_window=336, rebalance=24))
    rng = np.random.default_rng(1)
    noise = pd.Series(np.sign(rng.standard_normal(len(df))), index=df.index)
    overlay = Component("noise", "directional", noise, dsr=0.5)  # no evidence
    pos = ensemble_position(sig, components=[overlay])
    expected = (sig["direction"] * sig["weight"]).fillna(0.0)
    pd.testing.assert_series_equal(pos, expected, check_names=False)


def test_unvalidated_modulator_is_noop():
    df = _ohlcv()
    sig = tsmom_signals(df, TsmomParams(lookback=720, vol_window=336, rebalance=24))
    rng = np.random.default_rng(2)
    mult = pd.Series(np.abs(rng.standard_normal(len(df))) + 0.1, index=df.index)
    overlay = Component("mult", "modulating", mult, dsr=0.5)
    pos = ensemble_position(sig, components=[overlay])
    expected = (sig["direction"] * sig["weight"]).fillna(0.0)
    pd.testing.assert_series_equal(pos, expected, check_names=False)


def test_directional_overlay_cannot_outvote_backbone():
    # Backbone says +1 everywhere; a fully-credible overlay says −1 everywhere.
    # With rho_max=0.5 the ensemble conviction stays positive (0.5·... cannot
    # flip a backbone of +1 once sign_agreement is low). At worst it shrinks.
    idx = pd.date_range("2023-01-01", periods=2000, freq="h")
    backbone = pd.Series(1.0, index=idx)
    contra = pd.Series(-1.0, index=idx)
    overlay = Component("contra", "directional", contra, dsr=1.0)
    g = aggregate_directional([overlay], backbone, rho_max=0.5, window=720)
    # sign_agreement between +1 and -1 is 0, so a_k = 0.5·1·0 = 0 → no effect
    assert (g >= 0).all()


def test_directional_overlay_tilts_when_agreeing():
    # Overlay agrees in sign but is weaker; credible overlay nudges conviction.
    idx = pd.date_range("2023-01-01", periods=2000, freq="h")
    backbone = pd.Series(np.where(np.arange(2000) % 2 == 0, 1.0, -1.0), index=idx)
    overlay = Component("agree", "directional", backbone.copy(), dsr=1.0)
    g = aggregate_directional([overlay], backbone, rho_max=0.5, window=100)
    # where they agree perfectly, conviction is pushed toward the ±1 clip
    assert g.abs().mean() >= backbone.abs().mean() - 1e-9


def test_hard_gate_zeroes_exposure():
    df = _ohlcv()
    sig = tsmom_signals(df, TsmomParams(lookback=720, vol_window=336, rebalance=24))
    gate = pd.Series(0.0, index=df.index)  # gate fully closed
    overlay = Component("regime_gate", "modulating", gate, dsr=0.5, is_gate=True)
    pos = ensemble_position(sig, components=[overlay])
    assert (pos.abs() < 1e-12).all()


def test_gate_open_is_noop():
    df = _ohlcv()
    sig = tsmom_signals(df, TsmomParams(lookback=720, vol_window=336, rebalance=24))
    gate = pd.Series(1.0, index=df.index)
    overlay = Component("regime_gate", "modulating", gate, dsr=0.5, is_gate=True)
    pos = ensemble_position(sig, components=[overlay])
    expected = (sig["direction"] * sig["weight"]).fillna(0.0)
    pd.testing.assert_series_equal(pos, expected, check_names=False)


def test_sign_agreement_bounds():
    idx = pd.date_range("2023-01-01", periods=500, freq="h")
    a = pd.Series(1.0, index=idx)
    b = pd.Series(1.0, index=idx)
    agree = sign_agreement(a, b, window=50)
    assert (agree >= 0).all() and (agree <= 1).all()
    assert agree.iloc[-1] == pytest.approx(1.0)


def test_mean1_modulator_preserves_average_leverage():
    # A credible modulator normalised to mean 1 should not systematically scale
    # the book up or down on average.
    idx = pd.date_range("2023-01-01", periods=4000, freq="h")
    rng = np.random.default_rng(5)
    mult = pd.Series(np.abs(rng.standard_normal(4000)) + 0.5, index=idx)
    comp = Component("m", "modulating", mult, dsr=1.0)
    M = aggregate_modulating([comp], window=500)
    # after warmup, the geometric factor hovers around 1 (no persistent drift)
    assert M.iloc[600:].mean() == pytest.approx(1.0, abs=0.25)


def test_invalid_kind_rejected():
    with pytest.raises(ValueError):
        Component("bad", "sideways", pd.Series([1.0]))
