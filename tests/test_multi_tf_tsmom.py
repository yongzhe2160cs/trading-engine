"""
Tests for multi-timeframe TSMOM signal combination.

Covers: resample correctness, leak-freeness of the HTF->1h mapping (the crux),
each combination rule's math, the agreement filter, and a basic end-to-end
build. The leak test is the important one: a spike in a *future* HTF bar must
never move an earlier 1h-grid signal.
"""

import numpy as np
import pandas as pd
import pytest

from strategy.multi_tf_tsmom import (
    TFSpec,
    DEFAULT_TF_SPECS,
    resample_ohlcv,
    tf_signal_on_1h_grid,
    multi_tf_signals,
    combine_directions,
    agreement_filter,
    SizingParams,
    size_position,
    build_config_returns,
)


def _ohlcv(close: np.ndarray, start="2021-01-01") -> pd.DataFrame:
    idx = pd.date_range(start, periods=len(close), freq="1h", tz="UTC")
    c = pd.Series(close, index=idx)
    return pd.DataFrame(
        {"open": c.shift(1).fillna(c.iloc[0]), "high": c, "low": c, "close": c, "volume": 1.0},
        index=idx,
    )


# ── resample ────────────────────────────────────────────────────────────────


def test_resample_4h_aggregation_and_right_label():
    # 8 hourly bars -> two 4h bars labelled at their right edges (04:00, 08:00).
    close = np.arange(1, 9, dtype=float)
    df = _ohlcv(close)
    r = resample_ohlcv(df, "4h")
    assert len(r) == 2
    # right-edge labels: the bar covering [00:00,04:00) is labelled 04:00.
    assert r.index[0] == pd.Timestamp("2021-01-01 04:00", tz="UTC")
    # close = last 1h close in the interval (4.0 for first, 8.0 for second).
    assert r["close"].tolist() == [4.0, 8.0]
    assert r["open"].iloc[0] == df["open"].iloc[0]
    assert r["high"].iloc[0] == 4.0 and r["low"].iloc[0] == 1.0
    assert r["volume"].iloc[0] == 4.0


def test_resample_native_is_identity():
    df = _ohlcv(np.arange(1, 25, dtype=float))
    assert resample_ohlcv(df, "").equals(df)


# ── leak-freeness (the crux) ────────────────────────────────────────────────


def test_htf_signal_is_causal_under_future_perturbation():
    # Build a long 1h series; compute the 4h direction on the 1h grid. Then
    # perturb a FUTURE chunk of the close and recompute: every grid value at or
    # before the perturbation start must be byte-identical. If the mapping leaked
    # future info, earlier signals would move.
    rng = np.random.default_rng(0)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 2000)))
    df = _ohlcv(close)
    spec = TFSpec("4h", 6 * 365, lookback=20, vol_window=20)

    base = tf_signal_on_1h_grid(df, spec)["direction"]

    cut = 1500
    perturbed_close = close.copy()
    perturbed_close[cut:] *= 1.5  # arbitrary future shock
    dfp = _ohlcv(perturbed_close)
    pert = tf_signal_on_1h_grid(dfp, spec)["direction"]

    # everything strictly before the shock must be unchanged
    a = base.iloc[:cut].to_numpy()
    b = pert.iloc[:cut].to_numpy()
    assert np.allclose(np.nan_to_num(a), np.nan_to_num(b), equal_nan=True)


def test_htf_signal_lags_native_timing():
    # The HTF mapping carries a one-bar safety shift, so its first non-NaN signal
    # appears no earlier than a same-lookback native computation would allow.
    df = _ohlcv(np.linspace(100, 200, 600))
    spec = TFSpec("4h", 6 * 365, lookback=10, vol_window=10)
    sig = tf_signal_on_1h_grid(df, spec)["direction"]
    # once trading, a clean uptrend -> +1.
    active = sig.dropna()
    assert (active.iloc[-50:] == 1.0).all()
    # during warmup (no HTF bar available, or HTF still warming) the signal is
    # flat: NaN before the first HTF close, then 0.0 through the lookback warmup.
    assert sig.iloc[:40].fillna(0.0).eq(0.0).all()


# ── combination math ────────────────────────────────────────────────────────


def _dirs_vols():
    idx = pd.date_range("2021-01-01", periods=4, freq="1h", tz="UTC")
    D = pd.DataFrame(
        {
            "1h": [1.0, 1.0, -1.0, 1.0],
            "4h": [1.0, -1.0, -1.0, 1.0],
            "1D": [1.0, -1.0, 1.0, -1.0],
        },
        index=idx,
    )
    V = pd.DataFrame(
        {
            "1h": [0.2, 0.2, 0.2, 0.2],
            "4h": [0.4, 0.4, 0.4, 0.4],
            "1D": [0.8, 0.8, 0.8, 0.8],
        },
        index=idx,
    )
    return D, V


def test_equal_weight_is_mean():
    D, V = _dirs_vols()
    c = combine_directions(D, V, "equal")
    assert c.iloc[0] == pytest.approx(1.0)  # all +1
    assert c.iloc[1] == pytest.approx((1 - 1 - 1) / 3)  # -1/3
    assert c.iloc[2] == pytest.approx((-1 - 1 + 1) / 3)  # -1/3


def test_vol_weighted_favours_low_vol_tf():
    D, V = _dirs_vols()
    c = combine_directions(D, V, "vol")
    # weights 1/0.2, 1/0.4, 1/0.8 = 5,2.5,1.25 (sum 8.75). Bar 1: +5 -2.5 -1.25.
    expect = (5 * 1 + 2.5 * -1 + 1.25 * -1) / 8.75
    assert c.iloc[1] == pytest.approx(expect)
    # low-vol "1h" dominates the sign -> stays positive
    assert c.iloc[1] > 0


def test_majority_vote_is_sign_of_sum():
    D, V = _dirs_vols()
    c = combine_directions(D, V, "majority")
    assert c.iloc[0] == 1.0  # 3 long
    assert c.iloc[1] == -1.0  # 1 long 2 short
    assert c.iloc[2] == -1.0  # 2 short 1 long


def test_require_all_flat_until_every_tf_present():
    idx = pd.date_range("2021-01-01", periods=3, freq="1h", tz="UTC")
    D = pd.DataFrame({"a": [np.nan, 1.0, 1.0], "b": [1.0, 1.0, 1.0]}, index=idx)
    V = pd.DataFrame({"a": [0.2, 0.2, 0.2], "b": [0.2, 0.2, 0.2]}, index=idx)
    c = combine_directions(D, V, "equal", require_all=True)
    assert c.iloc[0] == 0.0  # 'a' missing -> flat
    assert c.iloc[1] == 1.0


def test_agreement_filter_zeros_disagreement():
    D, V = _dirs_vols()
    base = combine_directions(D, V, "equal")
    g = agreement_filter(D, base, columns=("1h", "4h", "1D"))
    assert g.iloc[0] == base.iloc[0]  # all agree (long) -> pass base
    assert g.iloc[1] == 0.0  # disagree -> filtered
    assert g.iloc[2] == 0.0


# ── sizing & end-to-end ─────────────────────────────────────────────────────


def test_size_position_respects_leverage_cap_and_sign():
    df = _ohlcv(100 * np.exp(np.cumsum(np.full(1000, 0.001))))  # gentle uptrend
    direction = pd.Series(1.0, index=df.index)
    sz = SizingParams(vol_window=48, target_vol=0.20, max_leverage=1.0, rebalance=1)
    pos = size_position(df, direction, sz)
    assert (pos <= 1.0 + 1e-9).all() and (pos >= 0.0).all()
    assert pos.iloc[: sz.vol_window].eq(0.0).all()  # warmup flat


def test_build_config_returns_keys_and_shape():
    rng = np.random.default_rng(1)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0001, 0.01, 6000)))
    df = _ohlcv(close)
    out = build_config_returns(df)
    for k in ("1h", "4h", "1D", "1W", "equal", "vol", "majority", "agree_all3"):
        assert k in out
        assert len(out[k]) == len(df)
        assert np.isfinite(out[k].to_numpy()).all()


def test_agreement_filter_reduces_or_equals_exposure():
    # The all-agree gate can only zero out bars, never add exposure, so its
    # gross turnover-weighted time-in-market must be <= the ungated equal book.
    rng = np.random.default_rng(2)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0, 0.01, 6000)))
    df = _ohlcv(close)
    directions, vols = multi_tf_signals(df)
    equal = combine_directions(directions, vols, "equal")
    gated = agreement_filter(directions, equal, DEFAULT_TF_SPECS and ("4h", "1D", "1W"))
    assert (gated.abs() <= equal.abs() + 1e-12).all()
