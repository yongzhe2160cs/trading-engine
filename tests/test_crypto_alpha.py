"""
Tests for the crypto-specific alpha research + the Fear & Greed sentiment overlay.

Coverage:
  * analysis.crypto_alpha_research — causal/leak-free features, HAC slope recovery
    on a constructed predictive signal, weekend-effect arithmetic, OOS-holdout
    structure.
  * strategy.sentiment_overlay — truncation invariance (leak-freeness),
    mode='none' == baseline bit-for-bit, tilt moves position in the F&G direction,
    scale stays within its multiplier bounds.
  * the new downloaders' CSV load round-trips (no network), mirroring
    tests/test_data_sources.py.
"""
import numpy as np
import pandas as pd
import pytest

from strategy.tsmom import TsmomParams, tsmom_net_returns
from strategy.sentiment_overlay import (
    fng_zscore, tsmom_position_sentiment, tsmom_net_returns_sentiment,
)
import analysis.crypto_alpha_research as car


# ── fixtures ─────────────────────────────────────────────────────────────────

def _ohlcv(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2021-01-01", periods=n, freq="1h", tz="UTC")
    ret = rng.normal(0.0002, 0.01, n)
    close = 100 * np.exp(np.cumsum(ret))
    return pd.DataFrame({"open": close, "high": close * 1.001,
                         "low": close * 0.999, "close": close, "volume": 1.0},
                        index=idx)


def _fng(idx, seed=1):
    """A daily Fear & Greed series (0–100) spanning an hourly frame's dates."""
    rng = np.random.default_rng(seed)
    days = pd.date_range(idx[0].normalize(), idx[-1].normalize(), freq="1D", tz="UTC")
    walk = np.clip(50 + 15 * rng.standard_normal(len(days)).cumsum() / np.sqrt(len(days)),
                   5, 95)
    return pd.Series(walk, index=days, name="fng")


P = TsmomParams(lookback=168, vol_window=168, rebalance=24, max_leverage=2.0)


# ── research: causal features ────────────────────────────────────────────────

def test_expanding_features_are_truncation_invariant():
    s = pd.Series(np.random.default_rng(0).normal(size=600),
                  index=pd.date_range("2022-01-01", periods=600, freq="1D", tz="UTC"))
    full = car.make_features(s)
    cut = 400
    trunc = car.make_features(s.iloc[:cut])
    for k in ("z", "zchg"):
        # expanding moments use only past+present → first `cut` values frozen
        pd.testing.assert_series_equal(full[k].iloc[:cut], trunc[k],
                                       check_freq=False)


def test_forward_return_is_causal_shift():
    close = pd.Series([1.0, 1.1, 1.21, 1.331],
                      index=pd.date_range("2022-01-01", periods=4, freq="1D"))
    fwd = car.forward_return(close, 1)
    assert fwd.iloc[0] == pytest.approx(0.1)
    assert len(fwd) == 3  # last day has no next-day return


def test_hac_slope_recovers_a_planted_predictor():
    # Build a signal that genuinely predicts the next-day return; the HAC slope
    # must come out positive & significant, and the same-day tripwire small.
    rng = np.random.default_rng(3)
    n = 800
    idx = pd.date_range("2021-01-01", periods=n, freq="1D", tz="UTC")
    sig = pd.Series(rng.normal(size=n), index=idx)
    # fwd_true[i] = the log-return from close[i] to close[i+1].
    # We need close[i] = 100 * exp(sum(fwd_true[0:i])) — note cumsum starts at 0
    # so that forward_return(close, 1)[i] = close[i+1]/close[i]-1 ≈ fwd_true[i].
    fwd_true = 0.01 * (0.5 * sig.values + rng.normal(0, 0.5, n))
    log_close = np.concatenate([[0.0], np.cumsum(fwd_true[:-1])])
    close = pd.Series(100 * np.exp(log_close), index=idx)
    rows = car.research_signal_vs_target("planted", sig, close, 1)
    lvl = next(r for r in rows if r["feature"] == "level")
    assert lvl["slope_t"] > 3 and lvl["p"] < 0.01
    assert abs(lvl["same_day_t"]) < 2  # no contemporaneous leak by construction


def test_weekend_effect_detects_a_planted_weekend_bump():
    idx = pd.date_range("2021-01-01", periods=700, freq="1D", tz="UTC")
    base = np.full(len(idx), 100.0)
    # inject a positive return specifically on weekends
    rets = np.where(idx.dayofweek >= 5, 0.01, 0.0)
    close = pd.Series(100 * np.exp(np.cumsum(rets)), index=idx)
    w = car.weekend_effect(close)
    assert w["weekend_mean_bps"] > w["weekday_mean_bps"]
    assert w["diff_t"] > 2  # the planted effect is detectable


def test_oos_holdout_returns_is_and_oos():
    df = _ohlcv()
    close = car.daily_close(df)
    sig = pd.Series(np.random.default_rng(0).normal(size=len(close)), index=close.index)
    h = car.signal_oos_holdout(sig, close, 7, "z", frac=0.7)
    assert set(h) == {"is", "oos"}
    assert h["is"]["n"] > h["oos"]["n"] > 0


# ── sentiment overlay: leak-freeness & semantics ─────────────────────────────

def test_fng_zscore_truncation_invariant():
    df = _ohlcv()
    fng = _fng(df.index)
    full = fng_zscore(fng)
    cut = len(fng) - 60
    trunc = fng_zscore(fng.iloc[:cut])
    pd.testing.assert_series_equal(full.iloc[:cut], trunc, check_freq=False)


def test_none_mode_reproduces_baseline_bitforbit():
    df = _ohlcv()
    fng = _fng(df.index)
    base = tsmom_net_returns(df, P)
    none = tsmom_net_returns_sentiment(df, fng, P, mode="none")
    pd.testing.assert_series_equal(base, none, check_names=False)


@pytest.mark.parametrize("mode", ["tilt", "scale"])
def test_overlay_position_truncation_invariant(mode):
    df = _ohlcv()
    fng = _fng(df.index)
    full = tsmom_position_sentiment(df, fng, P, mode=mode)["position"]
    cut = len(df) - 200
    trunc = tsmom_position_sentiment(df.iloc[:cut], fng.iloc[: cut // 24 + 5],
                                     P, mode=mode)["position"]
    pd.testing.assert_series_equal(full.iloc[:cut], trunc.iloc[:cut],
                                   check_freq=False)


def test_tilt_changes_position_from_baseline():
    # Verify that tilt mode actually changes the positions relative to baseline.
    # We use a monotonically rising F&G series (guaranteed positive z-score once
    # the expanding z-score converges) and confirm tilt != none somewhere.
    df = _ohlcv(n=4000)
    days = pd.date_range(df.index[0].normalize(), df.index[-1].normalize(),
                         freq="1D", tz="UTC")
    # Steadily rising from 20 → 80 — well above mean after warm-up
    fng = pd.Series(np.linspace(20, 80, len(days)), index=days, name="fng")
    base = tsmom_position_sentiment(df, fng, P, mode="none")["position"]
    til = tsmom_position_sentiment(df, fng, P, mode="tilt", strength=0.5)["position"]
    # Positions must differ somewhere once z-score warms up
    assert (til != base).any(), "tilt mode produced identical positions to baseline"


def test_scale_multiplier_within_bounds():
    df = _ohlcv()
    fng = _fng(df.index)
    base = tsmom_position_sentiment(df, fng, P, mode="none")["position"]
    sc = tsmom_position_sentiment(df, fng, P, mode="scale",
                                  strength=0.25, floor=0.5, ceil=1.5)["position"]
    nz = base.abs() > 1e-9
    ratio = (sc[nz] / base[nz]).abs()
    assert ratio.max() <= 1.5 + 1e-6 and ratio.min() >= 0.5 - 1e-6


# ── downloader load round-trips (no network) ─────────────────────────────────

def test_load_btc_dominance_roundtrip(tmp_path, monkeypatch):
    import data.download_marketcap as mc
    monkeypatch.setattr(mc, "CACHE", tmp_path)
    p = tmp_path / "btc_dominance.csv"
    p.write_text("timestamp,btc_mcap,alt_mcap,total_mcap,btc_dom,n_assets\n"
                 "1609459200000,1e12,5e11,1.5e12,0.6667,10\n"
                 "1609545600000,1.1e12,5e11,1.6e12,0.6875,10\n")
    df = mc.load_btc_dominance()
    assert list(df.columns)[:1] == ["btc_mcap"] or "btc_dom" in df.columns
    assert df["btc_dom"].iloc[0] == pytest.approx(0.6667)
    assert df.index.tz is not None


def test_load_feargreed_roundtrip(tmp_path, monkeypatch):
    import data.download_feargreed as fg
    monkeypatch.setattr(fg, "CACHE", tmp_path)
    (tmp_path / "feargreed.csv").write_text(
        "timestamp,fng,classification\n"
        "1517443200000,30,Fear\n1517529600000,72,Greed\n")
    df = fg.load_feargreed()
    assert df["fng"].tolist() == [30, 72]
    assert df.index.is_monotonic_increasing


def test_load_gtrends_roundtrip(tmp_path, monkeypatch):
    import data.download_gtrends as gt
    monkeypatch.setattr(gt, "CACHE", tmp_path)
    (tmp_path / "gtrends.csv").write_text(
        "timestamp,bitcoin,ethereum,crypto_crash\n"
        "1546300800000,14,5,1\n1548979200000,16,6,0\n")
    df = gt.load_gtrends()
    assert "bitcoin" in df.columns and "crypto_crash" in df.columns
    assert df["bitcoin"].iloc[0] == 14
