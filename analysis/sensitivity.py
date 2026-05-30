"""
Parameter sensitivity analysis for the trading strategy.

Tests one parameter at a time while holding all others at defaults,
across multiple synthetic seeds — produces a stability table showing
how much each metric varies as the parameter swings.

Usage:
    from analysis.sensitivity import run_sensitivity, build_sensitivity_report
"""
from __future__ import annotations

import itertools
from dataclasses import replace as dc_replace
from typing import Any

import numpy as np
import pandas as pd

from config.settings import StrategyParams, RESULTS_DIR
from backtest.engine import run_backtest
from utils.logger import get_logger

log = get_logger("sensitivity")


# ── Parameter sweep definitions ────────────────────────────────────────────────

SENSITIVITY_GRID: dict[str, list] = {
    "ema_fast":      [10, 15, 20, 25, 30],
    "ema_slow":      [30, 40, 50, 60, 70],
    "rsi_ob":        [55, 60, 65, 70, 75],
    "rsi_os":        [25, 30, 35, 40, 45],
    "atr_sl_mult":   [1.0, 1.5, 2.0, 2.5, 3.0],
    "atr_tp_mult":   [1.5, 2.0, 2.5, 3.0, 3.5],
    "adx_threshold": [15.0, 20.0, 25.0, 30.0, 35.0],
    "trail_be_r":    [0.5, 1.0, 1.5, 2.0, 2.5],
    "trail_atr_mult":[0.5, 1.0, 1.5, 2.0, 2.5],
}

_BASE = StrategyParams()


def _parse_metric(metrics: dict, key: str) -> float:
    v = metrics.get(key, "0%").replace("%", "")
    try:
        return float(v)
    except (ValueError, TypeError):
        return 0.0


def _run_one(params: StrategyParams, df: pd.DataFrame, symbol: str) -> dict:
    try:
        result = run_backtest(df, symbol, params=params)
        m = result.metrics()
        return {
            # honest calendar Sharpe (per-trade "sharpe" overstates at low exposure)
            "sharpe":       _parse_metric(m, "sharpe_daily"),
            "total_return": _parse_metric(m, "total_return"),
            "max_drawdown": _parse_metric(m, "max_drawdown"),
            "win_rate":     _parse_metric(m, "win_rate"),
            "n_trades":     m.get("n_trades", 0),
        }
    except Exception as e:
        log.debug(f"  _run_one failed: {e}")
        return {"sharpe": 0, "total_return": 0, "max_drawdown": 0,
                "win_rate": 0, "n_trades": 0}


def run_sensitivity(
    dfs: list[pd.DataFrame],
    param_name: str,
    param_values: list,
    base_params: StrategyParams | None = None,
) -> pd.DataFrame:
    """
    Sweep param_name over param_values, averaging results across all dfs.
    Returns a DataFrame with one row per param value.
    """
    base = base_params or _BASE
    # Guard ema_fast < ema_slow
    rows = []
    for val in param_values:
        if param_name == "ema_fast" and val >= base.ema_slow:
            continue
        if param_name == "ema_slow" and val <= base.ema_fast:
            continue
        params = dc_replace(base, **{param_name: val})
        results_per_seed = [
            _run_one(params, df, f"synth_{i}")
            for i, df in enumerate(dfs)
        ]
        avg = {k: np.mean([r[k] for r in results_per_seed])
               for k in results_per_seed[0]}
        avg[param_name] = val
        rows.append(avg)

    df_out = pd.DataFrame(rows).set_index(param_name)
    return df_out


def build_sensitivity_report(
    dfs: list[pd.DataFrame],
    param_grid: dict | None = None,
    save_csv: bool = True,
) -> pd.DataFrame:
    """
    Run sensitivity analysis for all parameters in param_grid.
    Returns a summary table: param × metric → (mean, std, range).
    """
    grid = param_grid or SENSITIVITY_GRID
    summary_rows = []

    for param_name, values in grid.items():
        log.info(f"  Sweeping {param_name}…")
        sweep_df = run_sensitivity(dfs, param_name, values)
        if sweep_df.empty:
            continue

        if save_csv:
            path = RESULTS_DIR / f"sensitivity_{param_name}.csv"
            sweep_df.to_csv(path)

        for metric in ["sharpe", "total_return", "max_drawdown", "win_rate"]:
            if metric not in sweep_df.columns:
                continue
            col = sweep_df[metric]
            summary_rows.append({
                "param":     param_name,
                "metric":    metric,
                "min":       col.min(),
                "max":       col.max(),
                "mean":      col.mean(),
                "std":       col.std(),
                "range":     col.max() - col.min(),
                "at_default": col.get(_BASE.__dict__.get(param_name, None), np.nan),
            })

    return pd.DataFrame(summary_rows)
