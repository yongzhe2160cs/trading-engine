"""
Tests for backtest/optimizer.py — objectives, grid search, walk-forward.
"""
import numpy as np
import pytest
from dataclasses import replace

from data.synthetic import make_gbm_series
from config.settings import StrategyParams
from backtest.engine import run_backtest
import backtest.optimizer as opt
from backtest.optimizer import (
    grid_search, optimize_trail_params, walk_forward,
    OBJECTIVES, sharpe_daily_obj, _metric,
)

# ADX off so synthetic data actually trades during optimisation
# long_only=False so the synthetic GBM folds have enough trades in both
# directions to exercise the optimiser machinery (policy is tested elsewhere).
BASE = StrategyParams(adx_filter=False, long_only=False)


@pytest.fixture(scope="module")
def df():
    return make_gbm_series(days=150, seed=42)


@pytest.fixture(autouse=True)
def _tiny_grids(monkeypatch):
    """Shrink the grids so the optimiser machinery is tested fast, not
    exhaustively (full grids are exercised in the offline run scripts)."""
    monkeypatch.setattr(opt, "PARAM_GRID", {
        "ema_fast":    [20, 25],
        "ema_slow":    [50, 60],
        "atr_sl_mult": [2.0],
    })
    monkeypatch.setattr(opt, "TRAIL_GRID", {
        "trail_be_r":     [1.0, 2.0],
        "trail_atr_mult": [1.0, 2.0],
    })


class TestObjectives:
    def test_metric_parses_formatted_values(self, df):
        r = run_backtest(df, "X", params=BASE)
        assert _metric(r, "total_return") == pytest.approx(
            float(r.metrics()["total_return"].replace("%", "")))
        assert np.isfinite(_metric(r, "sharpe_daily"))

    def test_metric_missing_key_returns_default(self, df):
        r = run_backtest(df, "X", params=BASE)
        assert _metric(r, "does_not_exist", default=-1.0) == -1.0

    def test_metric_non_finite_value_returns_default(self):
        result = type("Result", (), {"metrics": lambda self: {"sharpe": float("nan")}})()
        assert _metric(result, "sharpe", default=-1.0) == -1.0

    def test_no_trades_returns_default(self):
        # ADX threshold so high nothing trades → metrics() has "error"
        empty = make_gbm_series(days=60, seed=1)
        p = StrategyParams(adx_filter=True, adx_threshold=100.0)
        r = run_backtest(empty, "X", params=p)
        assert sharpe_daily_obj(r) == -999.0

    def test_all_objectives_callable(self, df):
        r = run_backtest(df, "X", params=BASE)
        for name, fn in OBJECTIVES.items():
            assert np.isfinite(fn(r)) or fn(r) == -999.0


class TestGridSearch:
    def test_returns_valid_params(self, df):
        best_p, best_s, results = grid_search(df, "X", base_params=BASE)
        assert best_p is not None
        assert best_p.ema_fast < best_p.ema_slow      # guard respected
        assert np.isfinite(best_s)
        assert not results.empty

    def test_respects_base_param_flags(self, df):
        """Feature flags in base_params carry through to every combo."""
        best_p, _, _ = grid_search(df, "X", base_params=BASE)
        assert best_p.adx_filter is False  # inherited from BASE

    def test_objective_changes_selection_metric(self, df):
        """The reported best score matches the chosen objective."""
        best_p, best_s, _ = grid_search(df, "X", base_params=BASE,
                                        score_fn=OBJECTIVES["return"])
        # Re-run the winner and confirm its return ≈ the reported best score
        r = run_backtest(df, "X", params=best_p)
        assert _metric(r, "total_return") == pytest.approx(best_s, abs=1e-6)

    def test_all_invalid_candidates_return_empty_results(self, df):
        best_p, best_s, results = grid_search(
            df, "X", base_params=BASE,
            param_grid={"ema_fast": [60], "ema_slow": [50]},
        )
        assert best_p is None
        assert best_s == -np.inf
        assert results.empty
        assert list(results.columns) == ["ema_fast", "ema_slow", "score", "n_trades"]

    def test_partial_grid_uses_base_params_for_ema_guard(self, df):
        best_p, _, results = grid_search(
            df, "X", base_params=BASE, param_grid={"atr_sl_mult": [2.0]},
        )
        assert best_p is not None
        assert not results.empty

    @pytest.mark.parametrize(
        "param_grid",
        [
            {},
            {"does_not_exist": [1]},
            {"ema_fast": []},
            {"ema_fast": list(range(101)), "ema_slow": list(range(101))},
        ],
    )
    def test_rejects_invalid_or_oversized_grids(self, df, param_grid):
        with pytest.raises(ValueError, match="param_grid"):
            grid_search(df, "X", base_params=BASE, param_grid=param_grid)


class TestTrailOptimisation:
    def test_returns_trail_params(self, df):
        best_p, best_s, results = optimize_trail_params(df, "X", base_params=BASE)
        assert best_p is not None
        assert best_p.trail_be_r in [0.5, 1.0, 1.5, 2.0]
        assert best_p.trail_atr_mult in [1.0, 1.5, 2.0, 2.5, 3.0]


class TestWalkForward:
    def test_produces_oos_folds(self, df):
        folds = walk_forward(df, "X", n_splits=3, base_params=BASE)
        assert len(folds) >= 1
        for f in folds:
            assert "metrics" in f and "params" in f

    @pytest.mark.parametrize("kwargs", [{"n_splits": 0}, {"n_splits": 53}, {"train_frac": 1.0}])
    def test_rejects_invalid_window_controls(self, df, kwargs):
        with pytest.raises(ValueError):
            walk_forward(df, "X", **kwargs)
