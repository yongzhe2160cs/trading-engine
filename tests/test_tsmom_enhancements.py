"""
Tests for the TSMOM signal-enhancement knobs (skip-period momentum, exponential
decay weighting, multi-scale vol targeting).

Discipline mirrors test_tsmom.py: every knob must (a) reduce to the baseline
bit-for-bit at its identity setting, (b) be causal / leak-free (warmup flat, no
final-bar equity jump), and (c) behave as economically intended on constructed
series. The *statistical* go/no-go (HAC p, bootstrap CI, OOS, folds) is the job of
the real-data evaluation harness (run_tsmom_enhance_compare.py); here we only lock
the mechanics so that harness is measuring what we think it is.
"""

import numpy as np
import pandas as pd
import pytest

from strategy.tsmom import (
    TsmomParams,
    tsmom_signals,
    realised_vol,
    multiscale_vol,
    _trailing_momentum,
    backtest_tsmom,
)


def _series_df(close: np.ndarray) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=len(close), freq="1h", tz="UTC")
    return pd.DataFrame({"close": close}, index=idx)


# ── baseline equivalence (identity settings reproduce the original signal) ─────


def test_defaults_are_baseline_equivalent():
    rng = np.random.default_rng(0)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 2000)))
    df = _series_df(close)
    p_default = TsmomParams(lookback=168, vol_window=168)
    p_explicit = TsmomParams(
        lookback=168, vol_window=168, skip=0, decay_halflife=None, vol_scales=None
    )
    a = tsmom_signals(df, p_default)
    b = tsmom_signals(df, p_explicit)
    for col in ("direction", "vol", "weight", "position"):
        assert np.allclose(a[col].to_numpy(), b[col].to_numpy(), equal_nan=True)


def test_skip_zero_matches_endpoint_return():
    rng = np.random.default_rng(1)
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 1000))))
    mom = _trailing_momentum(close, lookback=168, skip=0, decay_halflife=None)
    endpoint = np.log(close / close.shift(168))
    assert np.allclose(mom.to_numpy(), endpoint.to_numpy(), equal_nan=True)


def test_multiscale_single_scale_equals_realised_vol():
    rng = np.random.default_rng(2)
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 1000))))
    a = realised_vol(close, 168, 24 * 365)
    b = multiscale_vol(close, 168, (1,), 24 * 365)
    assert np.allclose(a.to_numpy(), b.to_numpy(), equal_nan=True)


# ── skip-period momentum ───────────────────────────────────────────────────────


def test_skip_uses_window_ended_skip_bars_back():
    # Rising for a long time, then a sharp recent dip. The endpoint (skip=0) signal
    # sees the dip; a skip that steps past the dip still sees the long uptrend.
    up = np.linspace(100, 300, 800)
    dip = np.linspace(300, 240, 60)  # recent reversal in the last 60 bars
    close = _series_df(np.concatenate([up, dip]))
    lb = 400
    no_skip = _trailing_momentum(close["close"], lb, skip=0, decay_halflife=None).iloc[-1]
    with_skip = _trailing_momentum(close["close"], lb, skip=60, decay_halflife=None).iloc[-1]
    # skip=60 ends the window right before the dip → strictly more bullish.
    assert with_skip > no_skip


def test_skip_warmup_covers_lookback_plus_skip():
    close = _series_df(np.linspace(100, 300, 1000))
    p = TsmomParams(lookback=100, vol_window=50, skip=48)
    sig = tsmom_signals(close, p)
    assert (sig["position"].iloc[:148] == 0).all()
    assert (sig["direction"].iloc[:148] == 0).all()
    # and it is active shortly after
    assert sig["direction"].iloc[200] != 0


def test_skip_leak_free_no_final_bar_jump():
    close = _series_df(np.linspace(100, 300, 800))
    m = backtest_tsmom(
        close, TsmomParams(lookback=100, vol_window=50, skip=24), fee_bps=0.0, slippage_bps=0.0
    )
    eq = m["equity_curve"]
    assert eq.iloc[-1] == pytest.approx(eq.iloc[-2], rel=1e-9)


def test_skip_direction_still_ternary():
    rng = np.random.default_rng(3)
    close = _series_df(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 1000))))
    sig = tsmom_signals(close, TsmomParams(lookback=100, vol_window=50, skip=24))
    assert set(np.unique(sig["direction"])).issubset({-1.0, 0.0, 1.0})


# ── exponential decay weighting ─────────────────────────────────────────────────


def test_decay_large_halflife_matches_endpoint_sign():
    # As halflife → ∞ the decay weights flatten to uniform → sign equals the plain
    # endpoint return's sign on the active region.
    rng = np.random.default_rng(4)
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 1500))))
    lb = 300
    endpoint = np.sign(np.log(close / close.shift(lb))).iloc[lb:]
    decayed = np.sign(_trailing_momentum(close, lb, 0, decay_halflife=1e9)).iloc[lb:]
    # allow a tiny handful of exact-zero-crossing disagreements
    agree = (endpoint.to_numpy() == decayed.to_numpy()).mean()
    assert agree > 0.99


def test_decay_weights_recent_more_than_endpoint():
    # Long downtrend then a fresh strong rally. Endpoint return over the whole
    # window is still negative, but a short-halflife decay (recent-weighted) should
    # flip positive — that is the whole point of the knob.
    down = np.linspace(300, 150, 500)
    rally = np.linspace(150, 230, 120)
    close = pd.Series(np.concatenate([down, rally]))
    lb = 600
    endpoint = _trailing_momentum(close, lb, 0, decay_halflife=None).iloc[-1]
    decayed = _trailing_momentum(close, lb, 0, decay_halflife=48).iloc[-1]
    assert endpoint < 0  # net over the whole window is down
    assert decayed > 0  # recent-weighted view is up
    assert decayed > endpoint


def test_decay_weights_normalised_to_mean():
    # On a constant per-bar log return, a weighted *mean* must return that return
    # regardless of halflife (weights sum to 1).
    r = 0.001
    close = pd.Series(100 * np.exp(np.arange(800) * r))
    val = _trailing_momentum(close, lookback=300, skip=0, decay_halflife=50).iloc[-1]
    assert val == pytest.approx(r, rel=1e-6)


def test_decay_leak_free_no_final_bar_jump():
    close = _series_df(np.linspace(100, 300, 800))
    m = backtest_tsmom(
        close,
        TsmomParams(lookback=200, vol_window=50, decay_halflife=48),
        fee_bps=0.0,
        slippage_bps=0.0,
    )
    eq = m["equity_curve"]
    assert eq.iloc[-1] == pytest.approx(eq.iloc[-2], rel=1e-9)


def test_decay_warmup_flat():
    close = _series_df(np.linspace(100, 300, 1000))
    p = TsmomParams(lookback=200, vol_window=50, decay_halflife=48)
    sig = tsmom_signals(close, p)
    assert (sig["position"].iloc[:201] == 0).all()


# ── multi-scale vol targeting ───────────────────────────────────────────────────


def test_multiscale_vol_positive_and_annualised():
    rng = np.random.default_rng(5)
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 1000))))
    v = multiscale_vol(close, 168, (1, 4, 24), 24 * 365)
    assert (v.dropna() > 0).all()


def test_multiscale_vol_matches_single_on_iid():
    # On (approximately) IID returns every scale annualises to ~the same number, so
    # multi-scale ≈ single-scale. Use a long series to average out sampling noise.
    rng = np.random.default_rng(6)
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 20000))))
    single = realised_vol(close, 500, 24 * 365).iloc[1000:].mean()
    multi = multiscale_vol(close, 500, (1, 4, 24), 24 * 365).iloc[1000:].mean()
    assert multi == pytest.approx(single, rel=0.10)


def test_multiscale_vol_targeting_scales_inversely_with_vol():
    rng = np.random.default_rng(7)
    low = 100 * np.exp(np.cumsum(0.0005 + 0.002 * rng.standard_normal(2000)))
    high = 100 * np.exp(np.cumsum(0.0005 + 0.02 * rng.standard_normal(2000)))
    p = TsmomParams(lookback=168, vol_window=168, vol_scales=(1, 4, 24))
    w_low = tsmom_signals(_series_df(low), p)["weight"].iloc[500:].mean()
    w_high = tsmom_signals(_series_df(high), p)["weight"].iloc[500:].mean()
    assert w_low > w_high


def test_multiscale_warmup_covers_window_plus_largest_scale():
    close = _series_df(np.linspace(100, 300, 2000))
    p = TsmomParams(lookback=100, vol_window=168, vol_scales=(1, 4, 24))
    sig = tsmom_signals(close, p)
    warmup = 168 + 24 - 1
    assert (sig["position"].iloc[:warmup] == 0).all()


def test_multiscale_leverage_cap_respected():
    close = 100 + np.arange(2000) * 0.001  # near-zero vol → cap must bind
    p = TsmomParams(lookback=100, vol_window=168, vol_scales=(1, 4, 24), max_leverage=2.0)
    sig = tsmom_signals(_series_df(close), p)
    assert sig["weight"].max() <= p.max_leverage + 1e-9


# ── composability ────────────────────────────────────────────────────────────


def test_all_knobs_compose_bounded_and_capped():
    rng = np.random.default_rng(8)
    close = _series_df(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 3000))))
    p = TsmomParams(
        lookbacks=(168, 336, 720),
        vol_window=336,
        skip=24,
        decay_halflife=120,
        vol_scales=(1, 4, 24),
        max_leverage=2.0,
    )
    sig = tsmom_signals(close, p)
    assert sig["direction"].abs().max() <= 1.0 + 1e-9
    assert sig["position"].abs().max() <= p.max_leverage + 1e-9
    # leak-free: final bar contributes nothing
    m = backtest_tsmom(close, p, fee_bps=0.0, slippage_bps=0.0)
    eq = m["equity_curve"]
    assert eq.iloc[-1] == pytest.approx(eq.iloc[-2], rel=1e-9)
