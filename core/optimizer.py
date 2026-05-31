import itertools
import math
import numpy as np
import pandas as pd
from core.backtester import Backtester, _finite_float
from core.strategy import VATFMRStrategy

MAX_PARAMETER_COMBINATIONS = 10_000


def _range_values(values, label):
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{label} must be a non-empty iterable")
    try:
        normalized = tuple(values)
    except TypeError as exc:
        raise ValueError(f"{label} must be a non-empty iterable") from exc
    if not normalized:
        raise ValueError(f"{label} must be a non-empty iterable")
    return normalized


def _split_ratio(value):
    if isinstance(value, bool):
        raise ValueError("train_ratio must be between 0 and 1")
    try:
        normalized = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("train_ratio must be between 0 and 1") from exc
    if not np.isfinite(normalized) or not 0 < normalized < 1:
        raise ValueError("train_ratio must be between 0 and 1")
    return normalized


class ParameterOptimizer:
    """
    Performs strategy parameter optimization using In-Sample and Out-of-Sample datasets
    to identify the most robust configuration and prevent overfitting.
    """
    def __init__(self, data_df, initial_capital=10000.0):
        if not isinstance(data_df, pd.DataFrame):
            raise ValueError("data_df must be a pandas DataFrame")
        self.df = data_df
        self.initial_capital = _finite_float(initial_capital, "initial_capital", 0.0)
        if self.initial_capital == 0:
            raise ValueError("initial_capital must be positive")
        
    def run_optimization(self, 
                         train_ratio=0.7, 
                         ema_fast_range=[9, 12],
                         ema_slow_range=[21, 26],
                         atr_mult_range=[2.0, 2.5, 3.0],
                         rsi_low_range=[25, 30],
                         rsi_high_range=[70, 75],
                         enable_shorting=False):
        """
        Splits data, evaluates all parameter permutations on the In-Sample training set,
        selects the best, and tests it on the Out-of-Sample testing set.
        """
        train_ratio = _split_ratio(train_ratio)
        if not isinstance(enable_shorting, bool):
            raise ValueError("enable_shorting must be a boolean")

        # Split into Train (In-Sample) and Test (Out-of-Sample)
        split_idx = int(len(self.df) * train_ratio)
        train_df = self.df.iloc[:split_idx]
        test_df = self.df.iloc[split_idx:]
        
        if len(train_df) < 50 or len(test_df) < 50:
            raise ValueError("Dataframe too small for optimization split. Need at least 100 rows.")
            
        print(f"Optimizing: In-Sample (Train) rows={len(train_df)}, Out-of-Sample (Test) rows={len(test_df)}")
        
        # Validate workload size before constructing the Cartesian product.
        ranges = (
            _range_values(ema_fast_range, "ema_fast_range"),
            _range_values(ema_slow_range, "ema_slow_range"),
            _range_values(atr_mult_range, "atr_mult_range"),
            _range_values(rsi_low_range, "rsi_low_range"),
            _range_values(rsi_high_range, "rsi_high_range"),
        )
        combinations = math.prod(len(values) for values in ranges)
        if combinations > MAX_PARAMETER_COMBINATIONS:
            raise ValueError(
                f"parameter grid exceeds {MAX_PARAMETER_COMBINATIONS} combinations")
        param_grid = itertools.product(*ranges)
        
        results = []
        best_sharpe = -float('inf')
        best_params = None
        
        backtester = Backtester(initial_capital=self.initial_capital)
        
        for idx, (ema_f, ema_s, atr_m, rsi_l, rsi_h) in enumerate(param_grid):
            # Check fast < slow
            if ema_f >= ema_s:
                continue
                
            strategy = VATFMRStrategy(
                ema_fast_period=ema_f,
                ema_slow_period=ema_s,
                atr_multiplier=atr_m,
                rsi_oversold=rsi_l,
                rsi_overbought=rsi_h,
                enable_shorting=enable_shorting
            )
            
            try:
                # Run on training (In-Sample)
                res = backtester.run(train_df, strategy)
                metrics = res['metrics']
                
                # We rank primarily by Sharpe Ratio. If Sharpe is zero/negative, we use Net Profit.
                score = metrics['sharpe_ratio'] if metrics['sharpe_ratio'] > 0 else (metrics['net_profit_pc'] / 100.0)
                if not np.isfinite(score):
                    raise ValueError("parameter set produced a non-finite score")
                
                param_dict = {
                    'ema_fast_period': ema_f,
                    'ema_slow_period': ema_s,
                    'atr_multiplier': atr_m,
                    'rsi_oversold': rsi_l,
                    'rsi_overbought': rsi_h
                }
                
                results.append({
                    'parameters': param_dict,
                    'metrics': metrics
                })
                
                if score > best_sharpe:
                    best_sharpe = score
                    best_params = param_dict
                    
            except Exception as e:
                print(f"Error evaluating parameter set index {idx}: {e}")
                
        if best_params is None:
            raise ValueError("No viable parameter sets could be successfully evaluated.")
            
        print(f"Optimal parameter set found: {best_params} with In-Sample Sharpe: {best_sharpe:.4f}")
        
        # 5. Evaluate the best parameters on the Out-of-Sample test set
        best_strategy = VATFMRStrategy(
            ema_fast_period=best_params['ema_fast_period'],
            ema_slow_period=best_params['ema_slow_period'],
            atr_multiplier=best_params['atr_multiplier'],
            rsi_oversold=best_params['rsi_oversold'],
            rsi_overbought=best_params['rsi_overbought'],
            enable_shorting=enable_shorting
        )
        
        oos_backtest = Backtester(initial_capital=self.initial_capital)
        oos_res = oos_backtest.run(test_df, best_strategy)
        
        # Standard backtest on full data for comparison
        full_backtest = Backtester(initial_capital=self.initial_capital)
        full_res = full_backtest.run(self.df, best_strategy)
        
        return {
            'best_parameters': best_params,
            'in_sample_results': results,
            'out_of_sample_metrics': oos_res['metrics'],
            'out_of_sample_trades': oos_res['trades'],
            'out_of_sample_charts': oos_res['charts'],
            'full_dataset_metrics': full_res['metrics']
        }
