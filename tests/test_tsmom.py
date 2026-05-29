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
