"""
Tests for BTC-ETH Kalman-filter statistical arbitrage.
"""

import numpy as np
import pandas as pd
import pytest

from strategy.stat_arb import (
    StatArbParams,
    kalman_hedge,
    stat_arb_signals,
    backtest_stat_arb,
)


def _idx(n):
    return pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")


def _cointegrated(n=2000, beta=0.9, alpha=0.5, noise=0.01, seed=0):
    """Build a cointegrated BTC/ETH pair: log(eth) = beta*log(btc)+alpha+stationary."""
    rng = np.random.default_rng(seed)
    log_btc = np.cumsum(rng.normal(0, 0.01, n)) + np.log(40000)
    # Stationary (mean-reverting) spread via an AR(1).
    spread = np.zeros(n)
    for t in range(1, n):
        spread[t] = 0.95 * spread[t - 1] + rng.normal(0, noise)
    log_eth = beta * log_btc + alpha + spread
    btc = pd.Series(np.exp(log_btc), index=_idx(n))
    eth = pd.Series(np.exp(log_eth), index=_idx(n))
    return btc, eth, spread


# -- Kalman filter -----------------------------------------------------------


def test_kalman_recovers_static_hedge_ratio():
    # y = 0.9 x + 0.5 + tiny noise -> filtered beta should converge near 0.9.
    btc, eth, _ = _cointegrated(n=3000, beta=0.9, alpha=0.5, noise=0.005, seed=1)
    beta, alpha, e, q = kalman_hedge(np.log(eth.values), np.log(btc.values))
    assert beta[-500:].mean() == pytest.approx(0.9, abs=0.15)


def test_kalman_innovation_variance_positive():
    btc, eth, _ = _cointegrated(seed=2)
    _, _, e, q = kalman_hedge(np.log(eth.values), np.log(btc.values))
    assert (q > 0).all()


def test_kalman_is_causal_length_preserved():
    btc, eth, _ = _cointegrated(n=500, seed=3)
    beta, alpha, e, q = kalman_hedge(np.log(eth.values), np.log(btc.values))
    assert len(beta) == len(alpha) == len(e) == len(q) == 500


# -- signals -----------------------------------------------------------------


def test_position_in_minus_one_zero_one():
    btc, eth, _ = _cointegrated(seed=4)
    sig = stat_arb_signals(btc, eth, StatArbParams())
    assert set(np.unique(sig["position"])).issubset({-1.0, 0.0, 1.0})


def test_no_position_during_warmup():
    btc, eth, _ = _cointegrated(seed=5)
    p = StatArbParams(warmup=300)
    sig = stat_arb_signals(btc, eth, p)
    assert (sig["position"].iloc[:300] == 0).all()


def test_enters_on_extreme_z():
    btc, eth, _ = _cointegrated(n=3000, noise=0.02, seed=6)
    sig = stat_arb_signals(btc, eth, StatArbParams(entry_z=2.0, exit_z=0.5))
    # With a genuinely mean-reverting spread, the strategy should take positions.
    assert (sig["position"] != 0).any()


def test_short_eth_when_z_high():
    # On a fresh entry from flat at high z, the ETH-leg position must be short.
    btc, eth, _ = _cointegrated(n=3000, noise=0.03, seed=7)
    p = StatArbParams(entry_z=1.5, exit_z=0.3)
    sig = stat_arb_signals(btc, eth, p)
    post = sig.iloc[p.warmup :]
    fresh_high = post[
        (post["zscore"] >= p.entry_z)
        & (post["position"].shift(1).fillna(0) == 0)
        & (post["position"] != 0)
    ]
    if len(fresh_high):
        assert (fresh_high["position"] == -1).all()


# -- backtest ----------------------------------------------------------------


def test_backtest_profits_on_mean_reverting_spread_before_costs():
    btc, eth, _ = _cointegrated(n=4000, noise=0.02, seed=8)
    m = backtest_stat_arb(btc, eth, StatArbParams(fee_bps=0.0, slippage_bps=0.0))
    assert m["total_return"] > 0
    assert m["sharpe"] > 0


def test_costs_reduce_returns():
    # seed=6/noise=0.03 reliably produces a tradeable spread (the synthetic
    # spread amplitude is seed-dependent; this seed exercises many round trips).
    btc, eth, _ = _cointegrated(n=4000, noise=0.03, seed=6)
    free_m = backtest_stat_arb(btc, eth, StatArbParams(fee_bps=0.0, slippage_bps=0.0))
    costed = backtest_stat_arb(btc, eth, StatArbParams(fee_bps=5.5, slippage_bps=2.0))[
        "total_return"
    ]
    assert free_m["n_trades"] > 0, "test data must produce trades to test cost impact"
    assert costed < free_m["total_return"]


def test_market_neutral_no_edge_on_random_walk_pair():
    # Two INDEPENDENT random walks are not cointegrated -> no genuine mean
    # reversion. A single seed can get lucky/unlucky on noise, so we average the
    # net return across several seeds: there should be no *systematic* edge.
    rets = []
    for seed in (10, 20, 30, 40, 50):
        rng = np.random.default_rng(seed)
        n = 3000
        btc = pd.Series(np.exp(np.cumsum(rng.normal(0, 0.01, n))) * 40000, index=_idx(n))
        eth = pd.Series(np.exp(np.cumsum(rng.normal(0, 0.01, n))) * 2500, index=_idx(n))
        m = backtest_stat_arb(btc, eth, StatArbParams(fee_bps=5.5, slippage_bps=2.0))
        rets.append(m["total_return"])
    assert np.mean(rets) < 0.3  # no consistent free lunch on uncointegrated pairs


def test_metrics_keys_present():
    btc, eth, _ = _cointegrated(n=1500, seed=11)
    m = backtest_stat_arb(btc, eth)
    for k in [
        "total_return",
        "cagr",
        "sharpe",
        "sortino",
        "max_drawdown",
        "calmar",
        "exposure",
        "n_trades",
        "final_equity",
        "equity_curve",
    ]:
        assert k in m
