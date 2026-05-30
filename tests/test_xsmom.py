"""
Tests for Cross-Sectional Momentum (XSMOM).

Covers: dollar-neutral ranking (top-N long / bottom-N short), leak-free warmup,
the daily rebalance throttle, cost/funding drag, and basic backtest sanity (a
universe with a clear momentum spread is profitable before costs).
"""
import numpy as np
import pandas as pd
import pytest

from strategy.xsmom import (
    XsmomParams,
    xsmom_weights,
    xsmom_net_returns,
    backtest_xsmom,
)


def _df(close):
    idx = pd.date_range("2024-01-01", periods=len(close), freq="1h", tz="UTC")
    return pd.DataFrame({"close": np.asarray(close, dtype=float)}, index=idx)


def _ramped_universe(n=2000, seed=0):
    """5 assets with monotonically different drifts → a stable momentum ranking:
    E (strongest up) > D > C > B > A (down)."""
    rng = np.random.default_rng(seed)
    drifts = {"A": -0.0004, "B": -0.0001, "C": 0.0001, "D": 0.0003, "E": 0.0006}
    data = {}
    for s, mu in drifts.items():
        ret = mu + 0.004 * rng.standard_normal(n)
        data[s] = _df(100 * np.exp(np.cumsum(ret)))
    return data


# ── weights ──────────────────────────────────────────────────────────────────

def test_weights_dollar_neutral_when_active():
    data = _ramped_universe()
    p = XsmomParams(lookback=200, n_long=2, n_short=2, rebalance=1)
    w = xsmom_weights(data, p)
    active = w.loc[(w != 0).any(axis=1)]
    # Each active row's weights sum to ~0 (dollar-neutral) and gross to ~2.
    assert np.allclose(active.sum(axis=1).to_numpy(), 0.0, atol=1e-9)
    assert np.allclose(active.abs().sum(axis=1).to_numpy(), 2.0, atol=1e-9)


def test_top_momentum_long_bottom_short():
    # Deterministic monotonic ramps (no noise) → an exact, stable ranking
    # E > D > C > B > A at every bar past warmup.
    n = 1000
    data = {s: _df(100 * np.exp(np.cumsum(np.full(n, mu))))
            for s, mu in {"A": -0.0004, "B": -0.0002, "C": 0.0,
                          "D": 0.0002, "E": 0.0004}.items()}
    p = XsmomParams(lookback=200, n_long=1, n_short=1, rebalance=1)
    w = xsmom_weights(data, p)
    last = w.iloc[-1]
    assert last["E"] > 0   # strongest momentum → long
    assert last["A"] < 0   # weakest momentum → short
    assert last["C"] == 0  # middle → flat


def test_weights_warmup_is_flat():
    data = _ramped_universe(n=800)
    p = XsmomParams(lookback=300, n_long=2, n_short=2, rebalance=1)
    w = xsmom_weights(data, p)
    # Before `lookback` bars no score exists → all weights zero.
    assert (w.iloc[:300] == 0).all().all()


def test_rebalance_holds_weights_between_grid_bars():
    data = _ramped_universe()
    p = XsmomParams(lookback=200, n_long=2, n_short=2, rebalance=24)
    w = xsmom_weights(data, p)
    start = 24 * (200 // 24 + 2)
    for s in range(start, len(w) - 24, 24):
        block = w.iloc[s:s + 24]
        assert (block.nunique() == 1).all()  # constant within each 24-bar block


# ── backtest ─────────────────────────────────────────────────────────────────

def test_profitable_on_clear_spread_before_costs():
    # Long the persistent winner / short the persistent loser → positive.
    data = _ramped_universe(seed=1)
    p = XsmomParams(lookback=200, n_long=2, n_short=2, rebalance=1)
    m = backtest_xsmom(data, p, fee_bps=0.0, slippage_bps=0.0)
    assert m["total_return"] > 0
    assert m["sharpe"] > 0


def test_costs_reduce_returns():
    data = _ramped_universe(seed=2)
    p = XsmomParams(lookback=200, n_long=2, n_short=2, rebalance=1)
    free = backtest_xsmom(data, p, fee_bps=0.0, slippage_bps=0.0)["total_return"]
    costed = backtest_xsmom(data, p, fee_bps=5.5, slippage_bps=5.0)["total_return"]
    assert costed < free


def test_funding_reduces_returns():
    data = _ramped_universe(seed=3)
    p = XsmomParams(lookback=200, n_long=2, n_short=2, rebalance=1)
    no_f = backtest_xsmom(data, p, fee_bps=0.0, slippage_bps=0.0, funding_bps=0.0)["total_return"]
    with_f = backtest_xsmom(data, p, fee_bps=0.0, slippage_bps=0.0, funding_bps=2.0)["total_return"]
    assert with_f < no_f


def test_rebalance_reduces_turnover():
    data = _ramped_universe(seed=4)
    fast = backtest_xsmom(data, XsmomParams(lookback=200, rebalance=1),
                          fee_bps=5.5, slippage_bps=5.0)
    slow = backtest_xsmom(data, XsmomParams(lookback=200, rebalance=24),
                          fee_bps=5.5, slippage_bps=5.0)
    assert slow["avg_turnover"] < fast["avg_turnover"]


def test_leak_free_last_bar_no_jump():
    data = _ramped_universe(seed=5)
    m = backtest_xsmom(data, XsmomParams(lookback=200, rebalance=24),
                       fee_bps=0.0, slippage_bps=0.0)
    eq = m["equity_curve"]
    assert eq.iloc[-1] == pytest.approx(eq.iloc[-2], rel=1e-9)


def test_metrics_keys_present():
    data = _ramped_universe(seed=6)
    m = backtest_xsmom(data, XsmomParams(lookback=200))
    for k in ["total_return", "cagr", "sharpe", "sortino", "max_drawdown",
              "calmar", "n_assets", "avg_turnover", "equity_curve", "net_returns"]:
        assert k in m
