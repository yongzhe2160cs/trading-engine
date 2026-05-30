"""
Tests for analysis.signal_research — causal feature construction and the HAC
predictive battery used to screen the alt-data signals.

The load-bearing property is no-look-ahead: every feature at bar t must be
computable from data up to t only (truncation invariance). We also check that the
battery correctly flags a planted predictive signal and clears pure noise.
"""
import numpy as np
import pandas as pd
import pytest

from analysis.signal_research import (
    expanding_z, make_features, quintile_spread, research_signal, daily_close,
)


def _daily(n=800, seed=0):
    idx = pd.date_range("2021-01-01", periods=n, freq="1D", tz="UTC")
    rng = np.random.default_rng(seed)
    return pd.Series(rng.normal(50, 8, n), index=idx), idx, rng


# ── causal features ──────────────────────────────────────────────────────────

def test_expanding_z_truncation_invariant():
    s, _, _ = _daily()
    full = expanding_z(s)
    cut = len(s) - 100
    trunc = expanding_z(s.iloc[:cut])
    pd.testing.assert_series_equal(full.iloc[:cut], trunc, check_freq=False)


def test_make_features_all_causal():
    s, _, _ = _daily()
    cut = len(s) - 100
    full = make_features(s)
    trunc = make_features(s.iloc[:cut])
    for k in full:
        # each feature's early values must not depend on later data
        a = full[k].iloc[:cut].dropna()
        b = trunc[k].reindex(a.index)
        pd.testing.assert_series_equal(a, b, check_freq=False, check_names=False)


def test_make_features_keys():
    s, _, _ = _daily()
    feats = make_features(s)
    assert set(feats) == {"level", "z", "chg", "zchg", "vov"}


# ── battery behaviour ────────────────────────────────────────────────────────

def test_research_flags_planted_signal():
    # Build a signal whose LEVEL genuinely predicts next-day return.
    s, idx, rng = _daily(n=900, seed=3)
    z = (s - s.mean()) / s.std()
    fwd = pd.Series(0.01 * z.values + rng.normal(0, 0.005, len(s)), index=idx)
    rows = research_signal("planted", s, fwd)
    level = next(r for r in rows if r["feature"] == "level")
    assert level["predictive"] is True
    assert level["slope_t"] > 3


def test_research_clears_pure_noise():
    s, idx, rng = _daily(n=900, seed=4)
    fwd = pd.Series(rng.normal(0, 0.01, len(s)), index=idx)  # unrelated
    rows = research_signal("noise", s, fwd)
    # At most a chance false-positive among 5 features; the LEVEL (the planted
    # channel in the other test) must be clean here.
    level = next(r for r in rows if r["feature"] == "level")
    assert level["predictive"] is False


def test_quintile_spread_sign_tracks_relationship():
    s, idx, rng = _daily(n=900, seed=5)
    z = (s - s.mean()) / s.std()
    fwd = pd.Series(0.01 * z.values + rng.normal(0, 0.003, len(s)), index=idx)
    # positive relationship → top-quintile fwd return exceeds bottom → positive spread
    assert quintile_spread(s, fwd) > 0


# ── daily resample helper ────────────────────────────────────────────────────

def test_daily_close_takes_last_print():
    idx = pd.date_range("2022-01-01", periods=48, freq="1h", tz="UTC")
    close = pd.Series(np.arange(48, dtype=float), index=idx)
    df = pd.DataFrame({"open": close, "high": close, "low": close,
                       "close": close, "volume": 1.0})
    d = daily_close(df)
    # day 0 last hourly close is hour 23 -> value 23; day 1 -> hour 47 -> 47
    assert d.iloc[0] == 23.0
    assert d.iloc[1] == 47.0
