"""
Tests for the Time-Series Momentum (TSMOM) strategy.

Covers: signal correctness (sign of trailing return), vol-targeting behaviour,
leverage cap, leak-free warmup, and basic backtest sanity (a clean trend should
be profitable before costs, costs should reduce returns).
"""
import numpy as np
import pandas as pd
import pytest

from strategy.tsmom import (
    TsmomParams,
    tsmom_signals,
    realised_vol,
    backtest_tsmom,
    backtest_tsmom_portfolio,
    latest_target_position,
    latest_target_positions,
    tsmom_net_returns,
)


def _series_df(close: np.ndarray) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=len(close), freq="1h", tz="UTC")
    return pd.DataFrame({"close": close}, index=idx)


# ── signals ────────────────────────────────────────────────────────────────

def test_direction_is_sign_of_trailing_return():
    # Strictly rising series → trailing return positive → direction +1.
    close = np.linspace(100, 200, 300)
    df = _series_df(close)
    p = TsmomParams(lookback=24, vol_window=24)
    sig = tsmom_signals(df, p)
    active = sig["direction"].iloc[max(p.lookback, p.vol_window):]
    assert (active == 1).all()


def test_direction_negative_on_downtrend():
    close = np.linspace(200, 100, 300)
    df = _series_df(close)
    p = TsmomParams(lookback=24, vol_window=24)
    sig = tsmom_signals(df, p)
    active = sig["direction"].iloc[max(p.lookback, p.vol_window):]
    assert (active == -1).all()


def test_direction_only_in_minus_one_zero_one():
    rng = np.random.default_rng(0)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 500)))
    sig = tsmom_signals(_series_df(close), TsmomParams(lookback=48, vol_window=48))
    assert set(np.unique(sig["direction"])).issubset({-1.0, 0.0, 1.0})


def test_warmup_is_flat_leak_free():
    close = np.linspace(100, 200, 300)
    p = TsmomParams(lookback=50, vol_window=50)
    sig = tsmom_signals(_series_df(close), p)
    warmup = max(p.lookback, p.vol_window)
    assert (sig["position"].iloc[:warmup] == 0).all()
    assert (sig["direction"].iloc[:warmup] == 0).all()


def test_leverage_cap_respected():
    # Very low vol → uncapped weight would explode; cap must bind.
    close = 100 + np.arange(500) * 0.001  # tiny drift, near-zero vol
    p = TsmomParams(lookback=24, vol_window=24, target_vol=0.20, max_leverage=2.0)
    sig = tsmom_signals(_series_df(close), p)
    assert sig["weight"].max() <= p.max_leverage + 1e-9


def test_vol_targeting_scales_inversely_with_vol():
    # Higher realised vol → smaller position weight.
    rng = np.random.default_rng(1)
    low_vol = 100 * np.exp(np.cumsum(0.0005 + 0.002 * rng.standard_normal(600)))
    high_vol = 100 * np.exp(np.cumsum(0.0005 + 0.02 * rng.standard_normal(600)))
    p = TsmomParams(lookback=48, vol_window=48)
    w_low = tsmom_signals(_series_df(low_vol), p)["weight"].iloc[100:].mean()
    w_high = tsmom_signals(_series_df(high_vol), p)["weight"].iloc[100:].mean()
    assert w_low > w_high


def test_realised_vol_positive_and_annualised():
    rng = np.random.default_rng(2)
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 500))))
    rv = realised_vol(close, 48, 24 * 365)
    assert (rv.dropna() > 0).all()


# ── multi-horizon blend ──────────────────────────────────────────────────────

def test_horizons_single_vs_blend():
    assert TsmomParams(lookback=100).horizons() == (100,)
    assert TsmomParams(lookbacks=(24, 48, 96)).horizons() == (24, 48, 96)
    # A non-empty lookbacks tuple overrides the scalar lookback.
    assert TsmomParams(lookback=100, lookbacks=(24, 48)).horizons() == (24, 48)


def test_blend_agreeing_horizons_equals_full_conviction():
    # All horizons agree (clean uptrend) → blended direction is +1, identical to
    # a single-lookback signal.
    close = np.linspace(100, 300, 1000)
    df = _series_df(close)
    blend = TsmomParams(lookbacks=(48, 96, 192), vol_window=48)
    sig = tsmom_signals(df, blend)
    active = sig["direction"].iloc[200:]
    assert np.allclose(active.to_numpy(), 1.0)


def test_blend_disagreeing_horizons_partial_conviction():
    # Construct a series where the short horizon is up but the long horizon is
    # down at the final bars: a recent rally after a longer decline. The blended
    # signal must be strictly between the two extremes (partial conviction).
    down = np.linspace(300, 100, 600)
    up = np.linspace(100, 180, 200)
    close = np.concatenate([down, up])
    df = _series_df(close)
    p = TsmomParams(lookbacks=(24, 480), vol_window=24)
    sig = tsmom_signals(df, p)
    last = sig["direction"].iloc[-1]
    # short horizon (24) sees up = +1, long horizon (480) sees down = -1 → mean 0.
    assert -1.0 < last < 1.0


def test_blend_direction_bounded_and_warmup_uses_longest():
    rng = np.random.default_rng(7)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 1000)))
    p = TsmomParams(lookbacks=(24, 168, 480), vol_window=48)
    sig = tsmom_signals(_series_df(close), p)
    assert sig["direction"].abs().max() <= 1.0 + 1e-9
    # Warmup must cover the LONGEST horizon, not the first one.
    assert (sig["position"].iloc[:480] == 0).all()


def test_blend_position_respects_leverage_cap():
    close = 100 + np.arange(1000) * 0.001  # near-zero vol
    p = TsmomParams(lookbacks=(24, 48), vol_window=24, max_leverage=2.0)
    sig = tsmom_signals(_series_df(close), p)
    assert sig["position"].abs().max() <= p.max_leverage + 1e-9


# ── backtest ────────────────────────────────────────────────────────────────

def test_backtest_profits_on_clean_uptrend_before_costs():
    close = np.linspace(100, 300, 1000)
    df = _series_df(close)
    p = TsmomParams(lookback=48, vol_window=48)
    m = backtest_tsmom(df, p, fee_bps=0.0, slippage_bps=0.0)
    assert m["total_return"] > 0
    assert m["sharpe"] > 0


def test_backtest_profits_on_clean_downtrend_via_shorts():
    close = np.linspace(300, 100, 1000)
    df = _series_df(close)
    p = TsmomParams(lookback=48, vol_window=48)
    m = backtest_tsmom(df, p, fee_bps=0.0, slippage_bps=0.0)
    assert m["total_return"] > 0  # short position profits as price falls


def test_costs_reduce_returns():
    close = np.linspace(100, 300, 1000)
    df = _series_df(close)
    p = TsmomParams(lookback=48, vol_window=48)
    free = backtest_tsmom(df, p, fee_bps=0.0, slippage_bps=0.0)["total_return"]
    costed = backtest_tsmom(df, p, fee_bps=5.5, slippage_bps=5.0)["total_return"]
    assert costed < free


# ── rebalance throttle ───────────────────────────────────────────────────────

def test_rebalance_one_is_unchanged():
    rng = np.random.default_rng(20)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 1000)))
    df = _series_df(close)
    base = TsmomParams(lookback=100, vol_window=100, rebalance=1)
    same = TsmomParams(lookback=100, vol_window=100)  # default rebalance=1
    a = tsmom_signals(df, base)["position"]
    b = tsmom_signals(df, same)["position"]
    assert np.allclose(a.to_numpy(), b.to_numpy())


def test_rebalance_holds_position_between_grid_bars():
    rng = np.random.default_rng(21)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 1200)))
    df = _series_df(close)
    p = TsmomParams(lookback=100, vol_window=100, rebalance=24)
    pos = tsmom_signals(df, p)["position"].to_numpy()
    warmup = 100
    # Within each 24-bar block past warmup, the position must be constant.
    for start in range(24 * ((warmup // 24) + 2), len(pos) - 24, 24):
        block = pos[start:start + 24]
        assert np.allclose(block, block[0])


def test_rebalance_reduces_turnover():
    rng = np.random.default_rng(22)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, 3000)))
    df = _series_df(close)
    fast = backtest_tsmom(df, TsmomParams(lookback=200, vol_window=200, rebalance=1),
                          fee_bps=5.5, slippage_bps=5.0)
    slow = backtest_tsmom(df, TsmomParams(lookback=200, vol_window=200, rebalance=24),
                          fee_bps=5.5, slippage_bps=5.0)
    assert slow["avg_turnover"] < fast["avg_turnover"]


def test_rebalance_is_leak_free():
    # The last bar still has no next-bar return → no equity jump on the final bar.
    close = np.linspace(100, 300, 800)
    m = backtest_tsmom(_series_df(close),
                       TsmomParams(lookback=48, vol_window=48, rebalance=24),
                       fee_bps=0.0, slippage_bps=0.0)
    eq = m["equity_curve"]
    assert eq.iloc[-1] == pytest.approx(eq.iloc[-2], rel=1e-9)


# ── live target position ─────────────────────────────────────────────────────

def test_latest_target_matches_last_signal_bar():
    rng = np.random.default_rng(30)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 1000)))
    df = _series_df(close)
    p = TsmomParams(lookback=100, vol_window=100, rebalance=24)
    sig = tsmom_signals(df, p)
    t = latest_target_position(df, p)
    assert t["position"] == pytest.approx(sig["position"].iloc[-1])
    assert t["direction"] == pytest.approx(sig["direction"].iloc[-1])
    assert t["asof"] == df.index[-1]


def test_latest_target_long_in_uptrend():
    close = np.linspace(100, 300, 1000)
    t = latest_target_position(_series_df(close),
                               TsmomParams(lookback=48, vol_window=48))
    assert t["direction"] > 0 and t["position"] > 0


def test_latest_target_short_in_downtrend():
    close = np.linspace(300, 100, 1000)
    t = latest_target_position(_series_df(close),
                               TsmomParams(lookback=48, vol_window=48))
    assert t["direction"] < 0 and t["position"] < 0


def test_latest_target_respects_leverage_cap():
    close = 100 + np.arange(1000) * 0.001  # near-zero vol
    t = latest_target_position(_series_df(close),
                               TsmomParams(lookback=48, vol_window=48, max_leverage=2.0))
    assert abs(t["position"]) <= 2.0 + 1e-9


def test_latest_target_positions_covers_all_assets():
    up = _series_df(np.linspace(100, 300, 800))
    down = _series_df(np.linspace(300, 100, 800))
    out = latest_target_positions({"UP": up, "DOWN": down},
                                  TsmomParams(lookback=48, vol_window=48))
    assert set(out) == {"UP", "DOWN"}
    assert out["UP"]["position"] > 0 and out["DOWN"]["position"] < 0


def test_latest_target_rejects_empty_frame():
    with pytest.raises(ValueError, match="must not be empty"):
        latest_target_position(_series_df(np.array([])))


# ── funding cost ─────────────────────────────────────────────────────────────

def test_funding_zero_is_noop():
    close = np.linspace(100, 300, 1000)
    df = _series_df(close)
    p = TsmomParams(lookback=48, vol_window=48)
    a = backtest_tsmom(df, p, fee_bps=5.5, slippage_bps=5.0, funding_bps=0.0)
    b = backtest_tsmom(df, p, fee_bps=5.5, slippage_bps=5.0)  # default 0
    assert a["total_return"] == pytest.approx(b["total_return"])
    assert a["total_funding_drag"] == 0.0


def test_funding_reduces_returns_for_held_book():
    # A near-always-in book pays funding through every settlement → lower return.
    close = np.linspace(100, 300, 2000)
    df = _series_df(close)
    p = TsmomParams(lookback=48, vol_window=48)
    free = backtest_tsmom(df, p, fee_bps=0.0, slippage_bps=0.0, funding_bps=0.0)
    fund = backtest_tsmom(df, p, fee_bps=0.0, slippage_bps=0.0, funding_bps=1.0)
    assert fund["total_return"] < free["total_return"]
    assert fund["total_funding_drag"] > 0.0


def test_funding_only_charged_at_settlement_hours():
    from strategy.tsmom import funding_drag
    idx = pd.date_range("2024-01-01", periods=48, freq="1h", tz="UTC")
    pos = pd.Series(1.0, index=idx)
    drag = funding_drag(idx, pos, funding_bps=10.0)
    charged = drag[drag > 0]
    # 48 hours → settlements at 00,08,16 each day → 6 charges; all at those hours.
    assert len(charged) == 6
    assert set(charged.index.hour.tolist()) == {0, 8, 16}
    assert np.allclose(charged.to_numpy(), 10.0 / 10_000.0)


def test_funding_scales_with_position_size():
    from strategy.tsmom import funding_drag
    idx = pd.date_range("2024-01-01", periods=24, freq="1h", tz="UTC")
    small = funding_drag(idx, pd.Series(0.5, index=idx), 10.0).sum()
    big = funding_drag(idx, pd.Series(2.0, index=idx), 10.0).sum()
    assert big == pytest.approx(4.0 * small)


def test_metrics_keys_present():
    close = 100 * np.exp(np.cumsum(np.random.default_rng(3).normal(0, 0.01, 500)))
    m = backtest_tsmom(_series_df(close))
    for k in ["total_return", "cagr", "sharpe", "sortino", "max_drawdown",
              "calmar", "exposure", "final_equity", "equity_curve"]:
        assert k in m


def test_no_lookahead_position_uses_next_bar_return():
    # The last bar has no next-bar return; its contribution must be zero (NaN→0),
    # i.e. the equity curve does not jump on the final bar.
    close = np.linspace(100, 300, 500)
    m = backtest_tsmom(_series_df(close), TsmomParams(lookback=24, vol_window=24),
                       fee_bps=0.0, slippage_bps=0.0)
    eq = m["equity_curve"]
    assert eq.iloc[-1] == pytest.approx(eq.iloc[-2], rel=1e-9)


@pytest.mark.parametrize("value", [0, float("nan"), float("inf")])
def test_signals_reject_invalid_close_values(value):
    df = _series_df(np.linspace(100, 200, 300))
    df.loc[df.index[0], "close"] = value
    with pytest.raises(ValueError, match="finite and positive"):
        tsmom_signals(df)


def test_signals_reject_missing_or_empty_data():
    with pytest.raises(ValueError, match="non-empty"):
        tsmom_signals(_series_df(np.array([])))
    with pytest.raises(ValueError, match="close column"):
        tsmom_signals(pd.DataFrame({"open": [1.0]}, index=pd.date_range(
            "2024-01-01", periods=1, freq="1h", tz="UTC")))


@pytest.mark.parametrize("index_transform", [lambda index: index[::-1], lambda index: index[:-1].append(index[-2:-1])])
def test_signals_reject_invalid_chronology(index_transform):
    df = _series_df(np.linspace(100, 200, 300))
    df.index = index_transform(df.index)
    with pytest.raises(ValueError, match="ordered and unique"):
        tsmom_signals(df)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"lookback": 0},
        {"lookback": 1.5},
        {"lookbacks": ()},
        {"lookbacks": [24, 48]},
        {"lookbacks": (24, 0)},
        {"lookbacks": (24, 48.5)},
        {"vol_window": 0},
        {"target_vol": 0},
        {"target_vol": float("nan")},
        {"max_leverage": 0},
        {"max_leverage": float("inf")},
        {"rebalance": 0},
        {"bars_per_year": 0},
        {"min_periods": 0},
    ],
)
def test_params_reject_invalid_values(kwargs):
    with pytest.raises(ValueError):
        TsmomParams(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"fee_bps": -1},
        {"slippage_bps": float("nan")},
        {"funding_bps": float("inf")},
        {"initial_equity": 0},
    ],
)
def test_backtest_rejects_invalid_costs_and_equity(kwargs):
    with pytest.raises(ValueError):
        backtest_tsmom(_series_df(np.linspace(100, 200, 300)), **kwargs)


def test_net_returns_rejects_negative_costs():
    with pytest.raises(ValueError):
        tsmom_net_returns(_series_df(np.linspace(100, 200, 300)), fee_bps=-1)


def test_portfolio_rejects_invalid_initial_equity():
    df = _series_df(np.linspace(100, 200, 300))
    with pytest.raises(ValueError):
        backtest_tsmom_portfolio({"BTC": df}, initial_equity=float("nan"))
