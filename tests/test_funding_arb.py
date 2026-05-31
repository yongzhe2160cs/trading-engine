"""
Tests for delta-neutral funding-rate arbitrage.
"""

import numpy as np
import pandas as pd
import pytest

from strategy.funding_arb import (
    FundingArbParams,
    funding_apr,
    round_trip_cost,
    funding_arb_signals,
    backtest_funding_arb,
    INTERVALS_PER_YEAR,
)


def _series(vals) -> pd.Series:
    idx = pd.date_range("2024-01-01", periods=len(vals), freq="8h", tz="UTC")
    return pd.Series(np.asarray(vals, dtype=float), index=idx)


def test_apr_annualises():
    s = _series([0.0001] * 10)  # 1bp/8h
    apr = funding_apr(s)
    assert apr.iloc[0] == pytest.approx(0.0001 * INTERVALS_PER_YEAR)


def test_round_trip_cost_counts_all_fills():
    p = FundingArbParams(fee_bps=5.5, slippage_bps=2.0, n_legs=2)
    # 2 legs × 2 fills (open+close) × (5.5+2.0)bps = 4 × 7.5bps = 30 bps
    assert round_trip_cost(p) == pytest.approx(0.0030)


def test_enters_when_funding_above_threshold():
    f = _series([0.0] * 5 + [0.0005] * 20)
    p = FundingArbParams(entry_rate=0.0001, exit_rate=0.00002, smooth=1)
    sig = funding_arb_signals(f, p)
    assert (sig["side"].iloc[5:] == 1).all()
    assert not sig["holding"].iloc[:5].any()


def test_stays_flat_when_funding_below_threshold():
    f = _series([0.00001] * 30)  # well below entry
    sig = funding_arb_signals(f, FundingArbParams(entry_rate=0.0001))
    assert not sig["holding"].any()


def test_harvests_negative_funding_via_reversed_book():
    f = _series([-0.0005] * 20)
    sig = funding_arb_signals(f, FundingArbParams(entry_rate=0.0001, allow_negative=True, smooth=1))
    assert (sig["side"] == -1).all()


def test_negative_funding_ignored_when_disallowed():
    f = _series([-0.0005] * 20)
    sig = funding_arb_signals(
        f, FundingArbParams(entry_rate=0.0001, allow_negative=False, smooth=1)
    )
    assert not sig["holding"].any()


def test_hysteresis_holds_through_dip():
    # Enter at high funding, dip between exit and entry → should stay open.
    f = _series([0.0005] * 5 + [0.00005] * 5 + [0.0005] * 5)
    p = FundingArbParams(entry_rate=0.0001, exit_rate=0.00002, smooth=1)
    sig = funding_arb_signals(f, p)
    assert sig["holding"].iloc[5:10].all()  # held through the dip (0.00005 > exit 0.00002)


def test_positive_funding_book_profits():
    f = _series([0.0005] * 200)  # steady positive funding
    m = backtest_funding_arb(f, FundingArbParams(entry_rate=0.0001, smooth=1))
    assert m["total_return"] > 0
    assert m["gross_funding"] > 0
    assert m["n_cycles"] == 1  # one continuous hold


def test_costs_charged_once_per_cycle():
    f = _series([0.0005] * 50)
    p = FundingArbParams(entry_rate=0.0001, smooth=1)
    m = backtest_funding_arb(f, p)
    assert m["total_tcost"] == pytest.approx(round_trip_cost(p))


def test_choppy_funding_erodes_to_costs():
    # Funding oscillates so the book opens/closes repeatedly → cost drag.
    pattern = ([0.0005] * 2 + [0.0] * 2) * 25
    f = _series(pattern)
    p = FundingArbParams(entry_rate=0.0001, exit_rate=0.00002, smooth=1)
    m = backtest_funding_arb(f, p)
    assert m["n_cycles"] > 1
    assert m["total_tcost"] > round_trip_cost(p)  # multiple cycles each pay round trip


def test_borrow_cost_reduces_return():
    f = _series([0.0005] * 200)
    free = backtest_funding_arb(
        f, FundingArbParams(entry_rate=0.0001, smooth=1, spot_borrow_apr=0.0)
    )
    costed = backtest_funding_arb(
        f, FundingArbParams(entry_rate=0.0001, smooth=1, spot_borrow_apr=0.10)
    )
    assert costed["total_return"] < free["total_return"]


def test_metrics_keys_present():
    f = _series(np.random.default_rng(0).normal(0.0001, 0.0002, 300))
    m = backtest_funding_arb(f)
    for k in [
        "total_return",
        "apr",
        "sharpe",
        "max_drawdown",
        "exposure",
        "n_cycles",
        "gross_funding",
        "total_tcost",
        "final_equity",
        "equity_curve",
    ]:
        assert k in m
