"""
Tests for the stress-testing / scenario-analysis runner (stress_test.py).

The pure analytics (window slicing, drawdown, recovery, short timing, tail beta)
are exercised on synthetic series with known answers — no real-data dependency.
A small synthetic two-asset book covers build_book / analyse_event / run end to
end, including the out-of-range (pre-cache) event path.
"""

import numpy as np
import pandas as pd
import pytest

import stress_test as S

# ── fixtures ────────────────────────────────────────────────────────────────────


def _series(values, start="2022-05-01", freq="1h"):
    idx = pd.date_range(start, periods=len(values), freq=freq, tz="UTC")
    return pd.Series(np.asarray(values, dtype=float), index=idx)


def _synth_assets(n_bars=4500, start="2022-01-01", seed=0):
    """Two synthetic OHLCV majors long enough to clear the lb=720/vol=336 warmup
    well before the May-2022 Luna anchor."""
    idx = pd.date_range(start, periods=n_bars, freq="1h", tz="UTC")
    rng = np.random.default_rng(seed)
    out = {}
    for i, sym in enumerate(("BTC_USDT_USDT", "ETH_USDT_USDT")):
        drift = 0.0001 if i == 0 else 0.00005
        close = 100.0 * np.exp(np.cumsum(rng.normal(drift, 0.012, n_bars)))
        out[sym] = pd.DataFrame(
            {
                "open": close,
                "high": close * 1.001,
                "low": close * 0.999,
                "close": close,
                "volume": 1.0,
            },
            index=idx,
        )
    return out


# ── window_slice ─────────────────────────────────────────────────────────────────


def test_window_slice_bounds():
    s = _series(range(24 * 30), start="2022-05-01")  # 30 days hourly
    anchor = pd.Timestamp("2022-05-10", tz="UTC")
    w = S.window_slice(s, anchor, days_before=5, days_after=20)
    assert w.index[0] >= anchor - pd.Timedelta(days=5)
    assert w.index[-1] <= anchor + pd.Timedelta(days=20)
    # left edge is inclusive at exactly -5d
    assert w.index[0] == anchor - pd.Timedelta(days=5)


# ── cum_return / max_drawdown ────────────────────────────────────────────────────


def test_cum_return_compounds():
    assert S.cum_return(_series([0.1, 0.1, 0.1])) == pytest.approx(0.331, rel=1e-9)
    assert S.cum_return(_series([])) == 0.0


def test_max_drawdown_known():
    # up 20% then down 50%: peak eq 1.2, trough 0.6 → dd -0.5.
    assert S.max_drawdown(_series([0.2, -0.5, 0.0])) == pytest.approx(-0.5, rel=1e-9)
    # monotonic up never draws down
    assert S.max_drawdown(_series([0.01, 0.02, 0.03])) == 0.0


# ── recovery_days ────────────────────────────────────────────────────────────────


def test_recovery_zero_when_no_drawdown():
    assert S.recovery_days(_series([0.01, 0.01, 0.01])) == 0.0


def test_recovery_none_when_unrecovered():
    # drop and stay down → never recovers prior peak within the series.
    assert S.recovery_days(_series([0.2, -0.5, 0.0, 0.0])) is None


def test_recovery_days_counts_from_trough_to_peak():
    # +20% (peak), -50% (trough), then enough to exceed the 1.2 peak.
    # bars are hourly; trough at bar1, recovery when eq >= 1.2 again.
    s = _series([0.2, -0.5, 1.0, 0.05])  # eq: 1.2, 0.6, 1.2, 1.26 → recovers at bar2
    rec = S.recovery_days(s)
    assert rec is not None
    # trough at idx 1 (2022-05-01 01:00), recovery at idx 2 (02:00) → 1h.
    assert rec == pytest.approx(1.0 / 24.0, rel=1e-6)


# ── short_timing ─────────────────────────────────────────────────────────────────


def test_short_timing_flags_pre_anchor_short():
    anchor = pd.Timestamp("2022-05-06", tz="UTC")  # bar 5*24=120
    # short for the whole window starting 5 days before anchor
    pos = _series([-0.5] * (24 * 25), start="2022-05-01")
    st = S.short_timing(pos, anchor)
    assert st["pos_at_anchor"] == pytest.approx(-0.5)
    assert st["frac_short"] == pytest.approx(1.0)
    assert st["frac_long"] == 0.0
    assert st["days_rel"] < 0  # flipped short before the anchor


def test_short_timing_flags_post_anchor_short():
    anchor = pd.Timestamp("2022-05-02", tz="UTC")  # bar 24
    # long for first 3 days, then short → first short is AFTER the anchor
    vals = [0.5] * (24 * 3) + [-0.5] * (24 * 5)
    pos = _series(vals, start="2022-05-01")
    st = S.short_timing(pos, anchor)
    assert st["pos_at_anchor"] == pytest.approx(0.5)  # long at anchor
    assert st["days_rel"] > 0  # turned short after the anchor
    assert 0.0 < st["frac_short"] < 1.0


def test_short_timing_never_short():
    pos = _series([0.3] * 100, start="2022-05-01")
    st = S.short_timing(pos, pd.Timestamp("2022-05-02", tz="UTC"))
    assert st["first_short"] is None
    assert st["days_rel"] is None
    assert st["frac_short"] == 0.0


def test_short_timing_empty():
    st = S.short_timing(pd.Series(dtype=float), pd.Timestamp("2022-05-02", tz="UTC"))
    assert np.isnan(st["pos_at_anchor"])
    assert st["first_short"] is None


# ── to_daily ─────────────────────────────────────────────────────────────────────


def test_to_daily_compounds_intraday():
    # 24 bars of +1% in one day → (1.01)^24 - 1 for that calendar day.
    r = _series([0.01] * 24, start="2022-05-01")
    d = S.to_daily(r)
    assert len(d) == 1
    assert d.iloc[0] == pytest.approx(1.01**24 - 1, rel=1e-9)


# ── tail_beta ────────────────────────────────────────────────────────────────────


def test_tail_beta_positive_relationship():
    # strat = 0.5 * btc on the tail → beta ~0.5, corr ~+1.
    idx = pd.date_range("2022-01-01", periods=400, freq="1D", tz="UTC")
    rng = np.random.default_rng(1)
    btc = pd.Series(rng.normal(0, 0.03, 400), index=idx)
    strat = 0.5 * btc + rng.normal(0, 1e-6, 400)
    tb = S.tail_beta(strat, btc, pct=0.05)
    assert tb["beta"] == pytest.approx(0.5, abs=0.05)
    assert tb["corr"] > 0.95
    assert tb["n_tail"] >= 3


def test_tail_beta_negative_relationship():
    # an inverse hedge: strat = -0.3 * btc on the tail → beta < 0.
    idx = pd.date_range("2022-01-01", periods=400, freq="1D", tz="UTC")
    rng = np.random.default_rng(2)
    btc = pd.Series(rng.normal(0, 0.03, 400), index=idx)
    strat = -0.3 * btc + rng.normal(0, 1e-6, 400)
    tb = S.tail_beta(strat, btc, pct=0.05)
    assert tb["beta"] < 0
    assert tb["corr"] < 0


def test_tail_beta_insufficient_data_is_nan():
    idx = pd.date_range("2022-01-01", periods=10, freq="1D", tz="UTC")
    s = pd.Series(np.arange(10, dtype=float), index=idx)
    tb = S.tail_beta(s, s, pct=0.05)
    assert np.isnan(tb["corr"]) and np.isnan(tb["beta"])


def test_tail_beta_uses_worst_btc_days_only():
    # tail threshold = 5% quantile of BTC; only those rows feed the regression.
    idx = pd.date_range("2022-01-01", periods=200, freq="1D", tz="UTC")
    rng = np.random.default_rng(3)
    btc = pd.Series(rng.normal(0, 0.02, 200), index=idx)
    strat = pd.Series(rng.normal(0, 0.02, 200), index=idx)
    tb = S.tail_beta(strat, btc, pct=0.05)
    assert tb["n_tail"] == pytest.approx(10, abs=1)  # ~5% of 200
    assert tb["btc_mean"] <= tb["threshold"]  # tail mean below the cut


# ── build_book / analyse_event / run (synthetic real-data path) ──────────────────


def test_build_book_aligns_series():
    data = _synth_assets()
    ctx = S.build_book(data, S.DEPLOY, fee_bps=5.5, slippage_bps=5.0, funding_bps=1.0)
    assert ctx["book"].index.equals(ctx["bh"].index)
    assert ctx["btc_key"] == "BTC_USDT_USDT"
    assert len(ctx["book"]) > 0
    # every asset has a position series
    assert set(ctx["pos"]) == set(data)


def test_analyse_event_in_range_has_metrics():
    data = _synth_assets()
    ctx = S.build_book(data, S.DEPLOY, 5.5, 5.0, 1.0)
    ev = S.StressEvent("Luna", "2022-05-09", "test")
    r = S.analyse_event(ev, ctx, data)
    assert r["available"] is True
    assert r["n_bars"] > 0
    for k in ("tsmom_ret", "bh_ret", "tsmom_maxdd", "bh_maxdd", "btc_drop"):
        assert k in r
    assert r["tsmom_maxdd"] <= 0.0 and r["bh_maxdd"] <= 0.0
    assert set(r["legs"]) == set(data)


def test_analyse_event_out_of_range_flagged():
    data = _synth_assets()  # starts 2022-01-01
    ctx = S.build_book(data, S.DEPLOY, 5.5, 5.0, 1.0)
    covid = S.StressEvent("COVID", "2020-03-12", "pre-data")
    r = S.analyse_event(covid, ctx, data)
    assert r["available"] is False
    assert "outside the data" in r["reason"]


def test_run_end_to_end_structure():
    data = _synth_assets()
    results, tail, tail_df, ctx = S.run(data, 5.5, 5.0, 1.0)
    assert len(results) == len(S.EVENTS)
    # at least the in-range synthetic Luna/3AC events are available
    assert any(r["available"] for r in results)
    assert {"corr", "beta", "n_tail", "n_all"} <= set(tail)


def test_real_events_cover_known_crises():
    names = [e.name for e in S.EVENTS]
    assert "FTX collapse" in names
    assert "Luna / UST collapse" in names
    # COVID is intentionally included even though it pre-dates the cache.
    assert "COVID crash" in names
    # anchors parse as real UTC timestamps
    for e in S.EVENTS:
        assert pd.Timestamp(e.anchor, tz="UTC") is not None


def test_save_html_writes_report(tmp_path):
    data = _synth_assets()
    results, tail, tail_df, ctx = S.run(data, 5.5, 5.0, 1.0)
    out = tmp_path / "stress.html"
    path = S.save_html(results, tail, tail_df, ctx, data, 1.0, out)
    assert path.exists()
    html = path.read_text()
    assert "Stress Test" in html and "Tail beta" in html
    assert "<html" in html and "</html>" in html
