"""
Tests for the order-execution cost model and the four execution studies.

Covers:
  * backtest.execution.CostModel — taker/limit cost, breakeven fill prob, impact
  * backtest.execution.bybit_fee_tier — VIP ladder lookup
  * backtest.execution.twap_cost_bps — impact vs timing decomposition
  * backtest.engine.run_backtest(post_only_entry=...) — passive entry integration
  * analysis.execution_study — the four studies on synthetic data
"""
import numpy as np
import pandas as pd
import pytest

from backtest.execution import (
    BYBIT_FEE_TIERS,
    CostModel,
    bybit_fee_tier,
    twap_cost_bps,
)


# ── CostModel: taker vs limit ───────────────────────────────────────────────────

def test_taker_cost_is_fee_plus_slippage():
    cm = CostModel(taker_bps=5.5, slippage_bps=5.0)
    assert cm.taker_cost_bps() == pytest.approx(10.5)


def test_expected_limit_cost_blends_maker_and_taker():
    cm = CostModel(taker_bps=5.5, maker_bps=2.0, slippage_bps=5.0,
                   adverse_fill_bps=1.0)
    assert cm.expected_limit_bps(fill_prob=1.0) == pytest.approx(2.0)
    assert cm.expected_limit_bps(fill_prob=0.0) == pytest.approx(5.5 + 5.0 + 1.0)
    expect = 0.7 * 2.0 + 0.3 * (5.5 + 5.0 + 1.0)
    assert cm.expected_limit_bps(fill_prob=0.7) == pytest.approx(expect)


def test_limit_cheaper_than_market_at_high_fill():
    cm = CostModel()
    assert cm.expected_limit_bps(fill_prob=0.9) < cm.taker_cost_bps()


def test_limit_costlier_than_market_below_breakeven():
    cm = CostModel()
    be = cm.breakeven_fill_prob()
    assert 0.0 <= be <= 1.0
    just_below = max(be - 0.05, 0.0)
    assert cm.expected_limit_bps(fill_prob=just_below) > cm.taker_cost_bps() - 1e-9


def test_breakeven_fill_prob_ties_costs():
    cm = CostModel()
    be = cm.breakeven_fill_prob()
    assert cm.expected_limit_bps(fill_prob=be) == pytest.approx(cm.taker_cost_bps())


def test_fill_prob_clamped():
    cm = CostModel()
    assert cm.expected_limit_bps(fill_prob=2.0) == cm.expected_limit_bps(fill_prob=1.0)
    assert cm.expected_limit_bps(fill_prob=-1.0) == cm.expected_limit_bps(fill_prob=0.0)


# ── Market impact ───────────────────────────────────────────────────────────────

def test_impact_zero_when_coef_zero():
    cm = CostModel(impact_coef=0.0)
    assert cm.impact_bps(1_000, 10_000) == 0.0


def test_impact_scales_with_participation():
    cm = CostModel(impact_coef=0.1)
    small = cm.impact_bps(1_000, 1_000_000)
    big = cm.impact_bps(10_000, 1_000_000)
    assert big == pytest.approx(10 * small)


def test_impact_handles_zero_volume():
    cm = CostModel(impact_coef=0.1)
    assert cm.impact_bps(1_000, 0) == 0.0


# ── Bybit fee tiers ─────────────────────────────────────────────────────────────

def test_fee_tier_retail_is_non_vip():
    t = bybit_fee_tier(0)
    assert t["tier"] == 0
    assert t["taker_bps"] == BYBIT_FEE_TIERS[0][1]


def test_fee_tier_monotonic_taker_decreasing():
    takers = [bybit_fee_tier(row[0])["taker_bps"] for row in BYBIT_FEE_TIERS]
    assert takers == sorted(takers, reverse=True)


def test_fee_tier_top_has_maker_rebate():
    top = bybit_fee_tier(10_000_000_000)
    assert top["maker_bps"] < 0
    assert top["tier"] == len(BYBIT_FEE_TIERS) - 1


def test_fee_tier_boundary_inclusive():
    row = BYBIT_FEE_TIERS[2]
    t = bybit_fee_tier(row[0])
    assert t["taker_bps"] == row[1]


# ── TWAP decomposition ──────────────────────────────────────────────────────────

def test_twap_reduces_impact():
    cm = CostModel(impact_coef=0.1)
    d = twap_cost_bps(1_000_000, 5_000_000, n_children=4, cost_model=cm,
                      per_bar_drift_bps=0.0)
    assert d["twap_impact_bps"] < d["oneshot_impact_bps"]
    assert d["twap_impact_bps"] == pytest.approx(d["oneshot_impact_bps"] / 4)
    assert d["impact_saving_bps"] > 0


def test_twap_timing_risk_grows_with_children():
    cm = CostModel(impact_coef=0.1)
    d3 = twap_cost_bps(1e6, 5e6, n_children=3, cost_model=cm, per_bar_drift_bps=10)
    d6 = twap_cost_bps(1e6, 5e6, n_children=6, cost_model=cm, per_bar_drift_bps=10)
    assert d6["timing_risk_bps"] > d3["timing_risk_bps"]


def test_twap_single_child_is_oneshot():
    cm = CostModel(impact_coef=0.1)
    d = twap_cost_bps(1e6, 5e6, n_children=1, cost_model=cm, per_bar_drift_bps=10)
    assert d["timing_risk_bps"] == 0.0
    assert d["impact_saving_bps"] == pytest.approx(0.0)


# ── Engine integration: post-only entry ─────────────────────────────────────────

def _bull_df(n=1500, seed=7):
    rng = np.random.default_rng(seed)
    log_ret = 0.0006 + 0.006 * rng.standard_normal(n)
    close = 30_000 * np.exp(np.cumsum(log_ret))
    cr = np.abs(rng.normal(0, 0.003, n))
    high = close * (1 + cr)
    low = close * (1 - cr)
    open_ = np.roll(close, 1)
    open_[0] = close[0]
    vol = rng.lognormal(10, 0.5, n) * 100
    idx = pd.date_range("2023-01-01", periods=n, freq="1h", tz="UTC")
    return pd.DataFrame({"open": open_, "high": high, "low": low,
                         "close": close, "volume": vol}, index=idx)


def test_post_only_entry_lowers_entry_cost():
    from backtest.engine import run_backtest
    from config.settings import StrategyParams
    df = _bull_df()
    p = StrategyParams(adx_filter=False)
    mkt = run_backtest(df, "X", params=p, fee_bps=5.5, slippage_bps=5)
    lim = run_backtest(df, "X", params=p, fee_bps=5.5, slippage_bps=5,
                       post_only_entry=True, maker_fill_prob=0.7)
    if not mkt.trades:
        pytest.skip("no trades generated for this synthetic series")
    assert len(mkt.trades) == len(lim.trades)
    fee_mkt = sum(t.fee for t in mkt.trades)
    fee_lim = sum(t.fee for t in lim.trades)
    assert fee_lim < fee_mkt


def test_post_only_entry_no_slippage_on_fill_price():
    from backtest.engine import run_backtest
    from config.settings import StrategyParams
    df = _bull_df()
    p = StrategyParams(adx_filter=False)
    mkt = run_backtest(df, "X", params=p, fee_bps=5.5, slippage_bps=20)
    lim = run_backtest(df, "X", params=p, fee_bps=5.5, slippage_bps=20,
                       post_only_entry=True, maker_fill_prob=0.7)
    if not mkt.trades:
        pytest.skip("no trades")
    m0, l0 = mkt.trades[0], lim.trades[0]
    if m0.side == "long":
        assert l0.entry_price <= m0.entry_price + 1e-9
    else:
        assert l0.entry_price >= m0.entry_price - 1e-9


def test_default_behaviour_unchanged():
    """post_only_entry defaults to False -> identical to legacy taker entry."""
    from backtest.engine import run_backtest
    from config.settings import StrategyParams
    df = _bull_df()
    p = StrategyParams(adx_filter=False)
    a = run_backtest(df, "X", params=p, fee_bps=5.5, slippage_bps=5)
    b = run_backtest(df, "X", params=p, fee_bps=5.5, slippage_bps=5,
                     post_only_entry=False)
    assert [t.entry_price for t in a.trades] == [t.entry_price for t in b.trades]
    assert [t.fee for t in a.trades] == [t.fee for t in b.trades]


# ── Execution studies on a TSMOM book ───────────────────────────────────────────

def _trend_df(n=3000, seed=11):
    rng = np.random.default_rng(seed)
    log_ret = 0.0004 + 0.007 * rng.standard_normal(n)
    close = 100 * np.exp(np.cumsum(log_ret))
    high = close * (1 + np.abs(rng.normal(0, 0.004, n)))
    low = close * (1 - np.abs(rng.normal(0, 0.004, n)))
    open_ = np.roll(close, 1)
    open_[0] = close[0]
    vol = rng.lognormal(12, 0.4, n)
    idx = pd.date_range("2022-01-01", periods=n, freq="1h", tz="UTC")
    return pd.DataFrame({"open": open_, "high": high, "low": low,
                         "close": close, "volume": vol}, index=idx)


def test_limit_vs_market_study_keys():
    from analysis.execution_study import limit_vs_market_tsmom
    from strategy.tsmom import TsmomParams
    df = _trend_df()
    r = limit_vs_market_tsmom(df, params=TsmomParams(lookback=168))
    for k in ("market", "limit", "return_uplift", "sharpe_uplift",
              "breakeven_fill_prob", "per_turnover_saving_bps", "total_turnover"):
        assert k in r
    assert r["per_turnover_saving_bps"] > 0
    assert r["total_turnover"] > 0


def test_fill_prob_sweep_monotonic():
    from analysis.execution_study import fill_prob_sweep
    from strategy.tsmom import TsmomParams
    df = _trend_df()
    rows = fill_prob_sweep(df, params=TsmomParams(lookback=168),
                           probs=(0.5, 0.7, 0.9, 1.0))
    costs = [row["limit_cost_bps"] for row in rows]
    assert costs == sorted(costs, reverse=True)
    uplifts = [row["return_uplift"] for row in rows]
    assert uplifts[-1] >= uplifts[0] - 1e-9


def test_entry_timing_study():
    from analysis.execution_study import entry_timing
    df = _trend_df()
    r = entry_timing(df)
    assert r["open"]["mean_gap_vs_open_bps"] == pytest.approx(0.0, abs=1e-6)
    assert r["intrabar_range_bps"] > 0
    for k in ("open", "close", "vwap"):
        assert "mean_abs_gap_bps" in r[k]


def test_twap_split_study_real_drift():
    from analysis.execution_study import twap_split_study
    df = _trend_df()
    r = twap_split_study(df, order_pct_of_daily_volume=0.05, n_children=3)
    assert r["per_bar_drift_bps"] > 0
    assert r["twap_impact_bps"] < r["oneshot_impact_bps"]
    assert r["participation_oneshot"] > 0


def test_fee_tier_study_orders_returns():
    from analysis.execution_study import fee_tier_study
    from strategy.tsmom import TsmomParams
    df = _trend_df()
    r = fee_tier_study(df, params=TsmomParams(lookback=168))
    tiers = r["tiers"]
    assert len(tiers) >= 3
    # Bigger accounts reach a cheaper VIP tier: round-trip cost is monotonically
    # non-increasing in account size, and the additive cost drag falls (the
    # rigorous, compounding-independent statement of "lower fees help").
    costs = [t["round_trip_cost_bps"] for t in tiers]
    assert costs == sorted(costs, reverse=True)
    drags = [t["total_cost_drag"] for t in tiers]
    assert drags == sorted(drags, reverse=True)
    assert tiers[-1]["cost_drag_saving_vs_retail"] >= 0
    assert tiers[0]["return_uplift_vs_retail"] == pytest.approx(0.0)
    assert tiers[0]["cost_drag_saving_vs_retail"] == pytest.approx(0.0)


def test_run_full_study_smoke():
    from analysis.execution_study import run_full_study
    from strategy.tsmom import TsmomParams
    df = _trend_df()
    rep = run_full_study(df, "SYNTH", params=TsmomParams(lookback=168))
    for k in ("limit_vs_market", "fill_prob_sweep", "entry_timing",
              "twap_split", "fee_tiers"):
        assert k in rep
