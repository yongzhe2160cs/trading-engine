"""
Tests for analysis/montecarlo.py — bootstrap distribution of outcomes.
"""
import argparse
import numpy as np
import pytest

from dataclasses import dataclass
import pandas as pd

from data.synthetic import make_gbm_series
from config.settings import StrategyParams
from backtest.engine import run_backtest, Trade
from analysis.montecarlo import bootstrap, format_report, simulation_count_arg


P = StrategyParams(adx_filter=False)


def _result_with_pnls(pnls, init=10_000.0):
    """Build a minimal stand-in result object with given net PnLs."""
    @dataclass
    class _R:
        trades: list
        equity_curve: pd.Series
    trades = []
    for x in pnls:
        # entry/exit chosen so net_pnl == x (long, size 1): fee/funding 0
        trades.append(Trade(symbol="X", side="long", entry_time=0, entry_price=100.0,
                            exit_time=1, exit_price=100.0 + x, size=1.0,
                            sl=90.0, tp=110.0, exit_reason="tp"))
    eq = pd.Series([init, init], index=pd.to_datetime(["2024-01-01", "2024-01-02"], utc=True))
    return _R(trades=trades, equity_curve=eq)


class TestBootstrap:
    def test_deterministic_with_seed(self):
        r = _result_with_pnls([10, -5, 8, -3, 12, -7])
        a = bootstrap(r, n_sims=200, seed=42)
        b = bootstrap(r, n_sims=200, seed=42)
        assert a == b

    def test_percentiles_ordered(self):
        df = make_gbm_series(days=300, seed=44)
        res = run_backtest(df, "X", params=P)
        s = bootstrap(res, n_sims=500, seed=1)
        assert s["return_p5"] <= s["return_median"] <= s["return_p95"]
        assert s["maxdd_p95"] <= s["maxdd_median"] <= 0.0  # worst-tail DD deepest

    def test_all_positive_pnls_no_loss_no_dd(self):
        r = _result_with_pnls([5, 10, 7, 3, 8])
        s = bootstrap(r, n_sims=300, seed=2)
        assert s["prob_loss"] == 0.0
        assert s["maxdd_median"] == pytest.approx(0.0, abs=1e-9)

    def test_all_negative_pnls_certain_loss(self):
        r = _result_with_pnls([-5, -10, -7, -3])
        s = bootstrap(r, n_sims=300, seed=3)
        assert s["prob_loss"] == 1.0
        assert s["maxdd_median"] < 0.0

    def test_dd_threshold_probs_present_and_valid(self):
        df = make_gbm_series(days=300, seed=45)
        res = run_backtest(df, "X", params=P)
        s = bootstrap(res, n_sims=300, seed=4, dd_thresholds=(0.05, 0.10))
        assert "prob_dd_gt_5pct" in s and "prob_dd_gt_10pct" in s
        assert 0.0 <= s["prob_dd_gt_5pct"] <= 1.0
        # breaching a smaller DD is at least as likely as a larger one
        assert s["prob_dd_gt_5pct"] >= s["prob_dd_gt_10pct"]

    def test_no_trades_error(self):
        df = make_gbm_series(days=40, seed=1)
        res = run_backtest(df, "X", params=StrategyParams(adx_filter=True, adx_threshold=100))
        assert "error" in bootstrap(res)

    def test_format_report_runs(self):
        r = _result_with_pnls([10, -5, 8])
        txt = format_report(bootstrap(r, n_sims=100, seed=5))
        assert "Monte Carlo" in txt and "P(loss)" in txt

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"n_sims": 0},
            {"n_sims": 100_001},
            {"dd_thresholds": (0,)},
            {"dd_thresholds": (float("nan"),)},
        ],
    )
    def test_rejects_invalid_workloads_and_thresholds(self, kwargs):
        with pytest.raises(ValueError):
            bootstrap(_result_with_pnls([10, -5, 8]), **kwargs)

    def test_rejects_non_finite_trade_pnl(self):
        with pytest.raises(ValueError, match="PnL"):
            bootstrap(_result_with_pnls([float("nan")]))


@pytest.mark.parametrize("value", ["-1", "100001", "nope"])
def test_simulation_count_arg_rejects_invalid_values(value):
    with pytest.raises(argparse.ArgumentTypeError):
        simulation_count_arg(value)
