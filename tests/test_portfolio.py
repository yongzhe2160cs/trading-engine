"""
Tests for analysis/portfolio.py — multi-symbol aggregation.
"""

import numpy as np
import pytest

from data.synthetic import make_gbm_series
from config.settings import StrategyParams
from backtest.engine import run_backtest
from analysis.portfolio import (
    combine_equity,
    portfolio_metrics,
    return_correlation,
)

P = StrategyParams(adx_filter=False)


@pytest.fixture(scope="module")
def results():
    out = {}
    for i, sym in enumerate(["BTC", "ETH", "SOL"]):
        df = make_gbm_series(days=300, seed=40 + i)
        out[sym] = run_backtest(df, sym, params=P)
    return out


class TestCombineEquity:
    def test_combined_starts_at_sum_of_initials(self, results):
        eq = combine_equity(results)
        assert eq.iloc[0] == pytest.approx(10_000 * len(results), rel=1e-6)

    def test_combined_index_is_union(self, results):
        eq = combine_equity(results)
        assert eq.index.is_monotonic_increasing
        # at least as long as the longest single curve
        longest = max(len(r.equity_curve) for r in results.values())
        assert len(eq) >= longest

    def test_no_results_raises(self):
        with pytest.raises(ValueError):
            combine_equity({})


class TestPortfolioMetrics:
    def test_returns_expected_keys(self, results):
        m = portfolio_metrics(results)
        for k in (
            "total_return",
            "max_drawdown",
            "sharpe_daily",
            "n_trades",
            "diversification",
            "final_equity",
        ):
            assert k in m

    def test_n_trades_is_sum(self, results):
        m = portfolio_metrics(results)
        assert m["n_trades"] == sum(len(r.trades) for r in results.values())

    def test_diversification_is_internally_consistent(self, results):
        """diversification == avg_sleeve_dd - portfolio_dd (in pp), and the
        portfolio drawdown is a valid negative fraction."""
        m = portfolio_metrics(results)
        div = float(m["diversification"].replace("%", "").replace("+", ""))
        avg_dd = float(m["avg_sleeve_dd"].replace("%", ""))
        port_dd = float(m["max_drawdown"].replace("%", ""))
        # benefit = port_dd - avg_dd (both negative); >0 when portfolio shallower
        assert div == pytest.approx(port_dd - avg_dd, abs=0.02)
        assert port_dd <= 0.0

    def test_empty_results_error(self):
        empty = {
            "X": run_backtest(
                make_gbm_series(days=40, seed=1),
                "X",
                params=StrategyParams(adx_filter=True, adx_threshold=100),
            )
        }
        assert "error" in portfolio_metrics(empty)


class TestReturnCorrelation:
    def test_corr_matrix_shape_and_diagonal(self, results):
        corr = return_correlation(results)
        assert corr.shape == (len(results), len(results))
        # diagonal is 1
        for s in results:
            assert corr.loc[s, s] == pytest.approx(1.0, abs=1e-6)

    def test_corr_values_in_range(self, results):
        corr = return_correlation(results)
        vals = corr.values[~np.isnan(corr.values)]
        assert (vals >= -1.0001).all() and (vals <= 1.0001).all()
