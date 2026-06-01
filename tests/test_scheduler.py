"""Tests for the execution-integration adapter (``execution/scheduler.py``).

Invariants from ``docs/design_execution_integration.md``:
  * a leg with current == target is skipped (zero delta);
  * |delta| below the no-trade band is skipped, at/above is planned;
  * each leg's schedule trades sum to its delta (conservation), sign preserved;
  * higher urgency ⇒ more front-loaded first slice;
  * gross_turnover == Σ|delta| over planned legs; skipped lists exactly the
    banded/zero legs;
  * open-from-0 and close-to-0 (symbol in only one of current/target) handled.
"""

from __future__ import annotations

import pytest

from execution.scheduler import SchedulerConfig, plan_rebalance


def _market(symbols, sigma=0.02, spread=0.5, adv=1e6):
    return {s: {"sigma": sigma, "spread": spread, "adv": adv} for s in symbols}


def test_zero_delta_is_skipped():
    current = {"BTC": 10.0, "ETH": 5.0}
    target = {"BTC": 10.0, "ETH": 5.0}
    out = plan_rebalance(current, target, _market(["BTC", "ETH"]))
    assert out["legs"] == {}
    assert set(out["skipped"]) == {"BTC", "ETH"}
    assert out["gross_turnover"] == 0.0


def test_delta_below_band_skipped_above_planned():
    current = {"BTC": 100.0, "ETH": 100.0}
    target = {"BTC": 100.5, "ETH": 110.0}  # BTC Δ=0.5 (small), ETH Δ=10
    cfg = SchedulerConfig(no_trade_band=1.0)
    out = plan_rebalance(current, target, _market(["BTC", "ETH"]), cfg)
    assert "BTC" in out["skipped"]
    assert "ETH" in out["legs"]
    assert out["legs"]["ETH"].delta == pytest.approx(10.0)


def test_frac_band():
    current = {"BTC": 1000.0}
    target = {"BTC": 1005.0}  # Δ=5, 0.5% of current
    cfg = SchedulerConfig(no_trade_frac=0.01)  # band = 10 contracts
    out = plan_rebalance(current, target, _market(["BTC"]), cfg)
    assert out["skipped"] == ["BTC"]


def test_schedule_conserves_delta_and_sign():
    current = {"BTC": 0.0, "ETH": 50.0}
    target = {"BTC": 30.0, "ETH": 10.0}  # BTC buy +30, ETH sell -40
    cfg = SchedulerConfig(n_intervals=10, urgency=0.5)
    out = plan_rebalance(current, target, _market(["BTC", "ETH"]), cfg)
    btc = out["legs"]["BTC"]
    eth = out["legs"]["ETH"]
    assert btc.schedule.trades.sum() == pytest.approx(30.0)
    assert eth.schedule.trades.sum() == pytest.approx(-40.0)
    # sign preserved: BTC all buys (>=0 net), ETH all sells (<=0 net)
    assert btc.delta > 0 and eth.delta < 0


def test_higher_urgency_more_frontloaded():
    current = {"BTC": 0.0}
    target = {"BTC": 100.0}
    mkt = _market(["BTC"])
    calm = plan_rebalance(current, target, mkt, SchedulerConfig(urgency=0.1, n_intervals=20))
    urgent = plan_rebalance(current, target, mkt, SchedulerConfig(urgency=0.9, n_intervals=20))
    assert urgent["legs"]["BTC"].schedule.trades[0] > calm["legs"]["BTC"].schedule.trades[0]


def test_gross_turnover_and_cost_aggregate():
    current = {"BTC": 0.0, "ETH": 0.0, "SOL": 100.0}
    target = {"BTC": 20.0, "ETH": 30.0, "SOL": 100.0}  # SOL unchanged
    out = plan_rebalance(current, target, _market(["BTC", "ETH", "SOL"]))
    assert out["gross_turnover"] == pytest.approx(50.0)
    assert out["skipped"] == ["SOL"]
    assert out["est_total_cost"] >= 0.0
    assert set(out["legs"]) == {"BTC", "ETH"}


def test_open_from_zero_and_close_to_zero():
    # NEW symbol only in target (open from 0); GONE symbol only in current (close).
    current = {"GONE": 25.0}
    target = {"NEW": 15.0}
    out = plan_rebalance(current, target, _market(["GONE", "NEW"]))
    assert out["legs"]["NEW"].delta == pytest.approx(15.0)
    assert out["legs"]["GONE"].delta == pytest.approx(-25.0)
    assert out["gross_turnover"] == pytest.approx(40.0)


def test_missing_market_data_does_not_crash():
    # A leg with no market entry falls back to from_market defaults (adv=1).
    current = {"BTC": 0.0}
    target = {"BTC": 5.0}
    out = plan_rebalance(current, target, market={})
    assert "BTC" in out["legs"]
    assert out["legs"]["BTC"].schedule.trades.sum() == pytest.approx(5.0)


def test_each_leg_cost_nonnegative():
    current = {"BTC": 0.0, "ETH": 0.0}
    target = {"BTC": 40.0, "ETH": -40.0}
    out = plan_rebalance(current, target, _market(["BTC", "ETH"]))
    for leg in out["legs"].values():
        assert leg.est_cost >= 0.0
        assert leg.est_variance >= 0.0
