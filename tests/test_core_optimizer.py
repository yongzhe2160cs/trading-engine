import pandas as pd
import pytest

from core.optimizer import ParameterOptimizer


def _frame(rows=100):
    return pd.DataFrame({"close": [1.0] * rows})


@pytest.mark.parametrize("train_ratio", [0, 1, float("nan"), True, None])
def test_rejects_invalid_train_ratio(train_ratio):
    with pytest.raises(ValueError, match="train_ratio"):
        ParameterOptimizer(_frame()).run_optimization(train_ratio=train_ratio)


def test_rejects_oversized_parameter_grid():
    values = range(11)
    with pytest.raises(ValueError, match="exceeds"):
        ParameterOptimizer(_frame()).run_optimization(
            ema_fast_range=values,
            ema_slow_range=values,
            atr_mult_range=values,
            rsi_low_range=values,
            rsi_high_range=values,
        )


def test_rejects_empty_parameter_range():
    with pytest.raises(ValueError, match="ema_fast_range"):
        ParameterOptimizer(_frame()).run_optimization(ema_fast_range=[])


def test_rejects_invalid_optimizer_inputs():
    with pytest.raises(ValueError, match="data_df"):
        ParameterOptimizer([])
    with pytest.raises(ValueError, match="initial_capital"):
        ParameterOptimizer(_frame(), initial_capital=float("nan"))
    with pytest.raises(ValueError, match="enable_shorting"):
        ParameterOptimizer(_frame()).run_optimization(enable_shorting=1)
