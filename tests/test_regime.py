"""Tests for the regime crisis gate (``strategy/regime.py``).

Invariants from ``docs/design_regime.md``:
  * a healthy trending book is never gated to cash;
  * a sustained crisis (negative book trend + correlation clustering) lasting
    longer than ``persist`` flips the gate to 0;
  * hysteresis: a transient dip shorter than ``persist`` does NOT flip the gate;
  * the deadband means re-entry requires a clearly better reading than ejection;
  * the gate is causal / leak-free (perturbing a future bar leaves past gate
    values unchanged);
  * single-sleeve and warmup edge cases don't crash.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from strategy.regime import (
    RegimeParams,
    avg_pairwise_corr,
    book_trend_health,
    regime_diagnostics,
    regime_gate,
)


def _sleeves(n, seed=0, mu=0.0, sigma=0.01, common=0.0):
    """n bars x 3 sleeves. ``common`` mixes a shared factor to lift correlation."""
    rng = np.random.default_rng(seed)
    shared = rng.standard_normal(n)
    cols = {}
    for i, name in enumerate(["BTC", "ETH", "SOL"]):
        idio = rng.standard_normal(n)
        r = mu + sigma * (common * shared + (1 - common) * idio)
        cols[name] = r
    idx = pd.date_range("2022-01-01", periods=n, freq="h")
    return pd.DataFrame(cols, index=idx)


def test_healthy_book_never_gated():
    # Steady positive drift, low correlation → trend health positive, never OFF.
    rets = _sleeves(4000, seed=1, mu=0.0008, sigma=0.01, common=0.0)
    p = RegimeParams(w_health=720, w_corr=336, persist=72)
    gate = regime_gate(rets, p)
    assert (gate == 1).all()


def test_sustained_crisis_flips_to_cash():
    # Healthy first half, then a long crisis block: strongly negative book returns
    # AND high cross-sleeve correlation (shared factor), lasting >> persist.
    good = _sleeves(2000, seed=2, mu=0.001, sigma=0.01, common=0.0)
    bad = _sleeves(2000, seed=3, mu=-0.004, sigma=0.02, common=0.95)
    bad.index = pd.date_range(good.index[-1] + pd.Timedelta(hours=1), periods=2000, freq="h")
    rets = pd.concat([good, bad])
    p = RegimeParams(w_health=336, w_corr=168, persist=72, h_off=-0.5, rho_off=0.7)
    gate = regime_gate(rets, p)
    # somewhere in the crisis block the gate must close
    assert (gate.iloc[2000:] == 0).any()
    # and it should be invested during the healthy run-up (after warmup)
    assert (gate.iloc[700:1900] == 1).all()


def test_hysteresis_blocks_transient_dip():
    # A crisis condition that holds for fewer than `persist` bars must NOT flip.
    good = _sleeves(2000, seed=4, mu=0.001, sigma=0.01, common=0.0)
    blip = _sleeves(30, seed=5, mu=-0.01, sigma=0.03, common=0.95)  # 30 < persist=72
    blip.index = pd.date_range(good.index[-1] + pd.Timedelta(hours=1), periods=30, freq="h")
    tail = _sleeves(500, seed=6, mu=0.001, sigma=0.01, common=0.0)
    tail.index = pd.date_range(blip.index[-1] + pd.Timedelta(hours=1), periods=500, freq="h")
    rets = pd.concat([good, blip, tail])
    p = RegimeParams(w_health=336, w_corr=168, persist=72)
    gate = regime_gate(rets, p)
    assert (gate == 1).all()  # transient never accumulates `persist` consecutive bars


def test_gate_is_causal():
    # Perturbing the LAST bar's returns must not change any earlier gate value.
    rets = _sleeves(3000, seed=7, mu=0.0, sigma=0.015, common=0.5)
    p = RegimeParams(w_health=336, w_corr=168, persist=48)
    g1 = regime_gate(rets, p)
    perturbed = rets.copy()
    perturbed.iloc[-1] = perturbed.iloc[-1] - 0.5
    g2 = regime_gate(perturbed, p)
    pd.testing.assert_series_equal(g1.iloc[:-1], g2.iloc[:-1])


def test_trend_health_sign_tracks_drift():
    up = _sleeves(2000, seed=8, mu=0.001, sigma=0.005)
    down = _sleeves(2000, seed=9, mu=-0.001, sigma=0.005)
    h_up = book_trend_health(up, 500).dropna()
    h_down = book_trend_health(down, 500).dropna()
    assert h_up.mean() > 0
    assert h_down.mean() < 0


def test_avg_pairwise_corr_higher_with_shared_factor():
    indep = _sleeves(3000, seed=10, common=0.0)
    coupled = _sleeves(3000, seed=11, common=0.9)
    c_indep = avg_pairwise_corr(indep, 336).dropna().mean()
    c_coupled = avg_pairwise_corr(coupled, 336).dropna().mean()
    assert c_coupled > c_indep
    assert c_coupled > 0.5


def test_single_sleeve_corr_is_one():
    rets = pd.DataFrame({"BTC": _sleeves(500, seed=12)["BTC"]})
    c = avg_pairwise_corr(rets, 168)
    assert (c == 1.0).all()


def test_diagnostics_frame_columns():
    rets = _sleeves(2000, seed=13, common=0.4)
    diag = regime_diagnostics(rets, RegimeParams(w_health=336, w_corr=168, persist=48))
    assert list(diag.columns) == ["trend_health", "avg_corr", "gate"]
    assert diag["gate"].isin([0.0, 1.0]).all()
    assert len(diag) == len(rets)


def test_gate_starts_risk_on_during_warmup():
    # During the warmup window (features NaN) the gate must default to invested.
    rets = _sleeves(800, seed=14, common=0.5)
    p = RegimeParams(w_health=720, w_corr=336, persist=72)
    gate = regime_gate(rets, p)
    assert gate.iloc[0] == 1.0
    assert (gate.iloc[:300] == 1.0).all()
