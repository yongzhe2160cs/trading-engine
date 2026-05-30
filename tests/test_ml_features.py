"""
Leak-freeness and correctness tests for the ML feature builder.

The single most important property of a predictor's feature matrix is that no
column at bar t uses information from after t. We assert this directly with a
*truncation-invariance* test: features computed on the full series must agree,
bar-for-bar, with features computed on a series truncated at some T<n. If any
feature peeked at a future bar, truncating away that future would change the
value at an earlier bar and the test would fail.
"""
import numpy as np
import pandas as pd
import pytest

from strategy.ml_features import (build_features, FEATURE_COLUMNS, CATEGORICAL,
                                   TSMOM_LOOKBACKS, stack_panel)


def _synth_ohlcv(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2022-01-01", periods=n, freq="1h", tz="UTC")
    ret = rng.normal(0, 0.01, n)
    close = 100 * np.exp(np.cumsum(ret))
    high = close * (1 + np.abs(rng.normal(0, 0.002, n)))
    low = close * (1 - np.abs(rng.normal(0, 0.002, n)))
    vol = rng.lognormal(5, 0.5, n)
    return pd.DataFrame({"open": close, "high": high, "low": low,
                         "close": close, "volume": vol}, index=idx)


def _synth_alt(index, seed=1):
    rng = np.random.default_rng(seed)
    dvol = pd.Series(50 + np.cumsum(rng.normal(0, 0.5, len(index))),
                     index=index, name="dvol_close").clip(lower=10)
    # Funding on an 8h grid (sparser than the bars), own timestamps.
    fidx = index[::8]
    funding = pd.Series(rng.normal(0, 1e-4, len(fidx)), index=fidx)
    return dvol, funding


def test_feature_columns_present():
    df = _synth_ohlcv()
    dvol, funding = _synth_alt(df.index)
    feats = build_features(df, dvol, funding)
    for c in FEATURE_COLUMNS:
        assert c in feats.columns, f"missing feature {c}"
    for c in ("y_sign", "y_ret", "fwd_ret"):
        assert c in feats.columns


def test_last_row_dropped_no_unlabeled_bar():
    df = _synth_ohlcv(n=500)
    feats = build_features(df)
    # Last bar has no next-bar return -> must be dropped.
    assert len(feats) == len(df) - 1
    assert feats["fwd_ret"].notna().all() or feats["fwd_ret"].iloc[:-0].notna().any()


def test_label_matches_next_bar_return():
    df = _synth_ohlcv(n=300)
    feats = build_features(df)
    close = df["close"]
    expected = (close.shift(-1) / close - 1.0).iloc[:-1]
    np.testing.assert_allclose(feats["fwd_ret"].to_numpy(),
                               expected.to_numpy(), rtol=1e-9)
    # y_sign is the sign of that return.
    assert (np.sign(feats["fwd_ret"]) == feats["y_sign"]).all()


def test_truncation_invariance_no_lookahead():
    """The core leak test: truncating future bars must not change any feature
    value at earlier bars (every feature is a function of past+present only)."""
    df = _synth_ohlcv(n=4000)
    dvol, funding = _synth_alt(df.index)
    full = build_features(df, dvol, funding)

    T = 3000
    trunc = build_features(df.iloc[:T], dvol[dvol.index <= df.index[T - 1]],
                           funding[funding.index <= df.index[T - 1]])
    # Compare on the overlapping region, excluding the truncated frame's last
    # (newly-unlabelled) bar.
    common = trunc.index[:-1]
    cols = [c for c in FEATURE_COLUMNS if c not in CATEGORICAL]
    a = full.loc[common, cols]
    b = trunc.loc[common, cols]
    # NaN pattern must match too.
    assert (a.isna() == b.isna()).all().all(), "NaN pattern changed under truncation"
    mask = a.notna() & b.notna()
    diff = (a[mask] - b[mask]).abs().max().max()
    assert diff < 1e-9, f"feature changed under truncation (max diff {diff}) -> look-ahead"


def test_iv_z_nan_when_no_dvol():
    df = _synth_ohlcv(n=300)
    feats = build_features(df, dvol_close=None, funding=None)
    assert feats["iv_z"].isna().all()
    assert feats["funding"].isna().all()


def test_vol_ratio_uses_trailing_mean():
    df = _synth_ohlcv(n=100)
    feats = build_features(df)
    # vol_ratio[t] = volume[t] / mean(volume[t-19..t]); reconstruct and compare.
    expected = (df["volume"] / df["volume"].rolling(20).mean()).iloc[:-1]
    np.testing.assert_allclose(feats["vol_ratio"].dropna().to_numpy(),
                               expected.dropna().to_numpy(), rtol=1e-9)


def test_calendar_features_in_range():
    df = _synth_ohlcv(n=300)
    feats = build_features(df)
    assert feats["dow"].between(0, 6).all()
    assert feats["hour"].between(0, 23).all()


def test_tsmom_sign_is_sign_of_trailing_return():
    df = _synth_ohlcv(n=3000)
    feats = build_features(df)
    for lb in TSMOM_LOOKBACKS:
        col, sign_col = f"tsmom_{lb}", f"tsmom_sign_{lb}"
        m = feats[col].notna()
        assert (np.sign(feats.loc[m, col]) == feats.loc[m, sign_col]).all()


def test_stack_panel_sorted_chronologically():
    df = _synth_ohlcv(n=500)
    panel = {"A": build_features(df), "B": build_features(df)}
    st = stack_panel(panel)
    assert "asset" in st.columns and "ts" in st.columns
    assert st["ts"].is_monotonic_increasing
    assert len(st) == sum(len(f) for f in panel.values())
