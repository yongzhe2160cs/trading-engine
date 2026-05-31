"""
Walk-forward optimiser.

Splits history into IN-SAMPLE (train) and OUT-OF-SAMPLE (test) windows,
finds the best StrategyParams in-sample, validates on out-of-sample.
Repeats across rolling windows to avoid over-fitting.
"""
import itertools
import copy
import math
from dataclasses import replace
from typing import Callable

import pandas as pd
import numpy as np

from config.settings import StrategyParams
from backtest.engine import run_backtest
from utils.logger import get_logger

log = get_logger("optimizer")
MAX_GRID_COMBINATIONS = 10_000


PARAM_GRID = {
    "ema_fast":    [15, 20, 25],
    "ema_slow":    [40, 50, 60],
    "rsi_ob":      [60, 70],
    "rsi_os":      [30, 40],
    "atr_sl_mult": [1.5, 2.0],
    "atr_tp_mult": [2.5, 3.0],
}

# Focused grid for trailing-stop parameters
TRAIL_GRID = {
    "trail_be_r":     [0.5, 1.0, 1.5, 2.0],
    "trail_atr_mult": [1.0, 1.5, 2.0, 2.5, 3.0],
}


def _metric(result, key: str, default: float = -999.0) -> float:
    """Parse a (possibly formatted) metric value from a BacktestResult."""
    m = result.metrics()
    if "error" in m or key not in m:
        return default
    try:
        value = float(str(m[key]).replace("%", "").replace("∞", "inf"))
        return value if math.isfinite(value) else default
    except Exception:
        return default


# ── Named optimisation objectives ──────────────────────────────────────────
# Default is the calendar-based daily Sharpe — the per-trade Sharpe ("sharpe")
# massively overstates risk-adjusted return at low exposure, so optimising on
# it selects params that look great on a handful of lucky trades. All metrics
# are already net of fees + funding.

def sharpe_daily_obj(result) -> float:
    return _metric(result, "sharpe_daily")

def sharpe_obj(result) -> float:
    return _metric(result, "sharpe")

def calmar_obj(result) -> float:
    return _metric(result, "calmar")

def return_obj(result) -> float:
    return _metric(result, "total_return")

OBJECTIVES = {
    "sharpe_daily": sharpe_daily_obj,
    "sharpe":       sharpe_obj,
    "calmar":       calmar_obj,
    "return":       return_obj,
}

# Default objective used throughout the optimiser.
_sharpe = sharpe_daily_obj   # name kept for backward compatibility


def _results_frame(rows: list[dict], keys: list[str]) -> pd.DataFrame:
    """Return a sortable result frame even when every candidate was rejected."""
    return pd.DataFrame(rows, columns=[*keys, "score", "n_trades"]).sort_values(
        "score", ascending=False
    )


def _grid_combinations(grid: dict[str, list]) -> tuple[list[str], list[tuple]]:
    """Validate and materialize a bounded Cartesian parameter grid."""
    if not isinstance(grid, dict) or not grid:
        raise ValueError("param_grid must be a non-empty mapping")
    unknown = set(grid) - set(StrategyParams.__dataclass_fields__)
    if unknown:
        raise ValueError(f"param_grid contains unknown parameter(s): {sorted(unknown)}")
    keys = list(grid)
    values = []
    for key in keys:
        candidates = grid[key]
        if not isinstance(candidates, (list, tuple)) or not candidates:
            raise ValueError(f"param_grid[{key!r}] must be a non-empty list or tuple")
        values.append(candidates)
    count = math.prod(len(candidates) for candidates in values)
    if count > MAX_GRID_COMBINATIONS:
        raise ValueError(f"param_grid exceeds {MAX_GRID_COMBINATIONS} combinations")
    return keys, list(itertools.product(*values))


def grid_search(
    df: pd.DataFrame,
    symbol: str,
    score_fn: Callable = _sharpe,
    base_params: StrategyParams | None = None,
    param_grid: dict[str, list] | None = None,
) -> tuple:
    """
    Exhaustive grid search over PARAM_GRID, starting from base_params.
    Pass base_params to fix feature flags (e.g. adx_filter=False for
    synthetic-data WFO where ADX > 25 is rarely satisfied).
    Returns (best_params, best_score, results_df).
    """
    from dataclasses import replace as dc_replace
    base   = base_params or StrategyParams()
    grid = PARAM_GRID if param_grid is None else param_grid
    keys, combos = _grid_combinations(grid)

    rows = []
    best_score  = -np.inf
    best_params = None

    for combo in combos:
        kw = dict(zip(keys, combo))
        params = dc_replace(base, **kw)
        # Guard resolved params so callers can search only a subset of fields.
        if params.ema_fast >= params.ema_slow:
            continue
        try:
            result = run_backtest(df, symbol, params=params)
            score  = score_fn(result)
            if not isinstance(score, (int, float)) or not math.isfinite(score):
                raise ValueError("objective score must be finite")
        except Exception as e:
            log.debug(f"Combo {kw} failed: {e}")
            continue

        rows.append({**kw, "score": score, "n_trades": len(result.trades)})
        if score > best_score and len(result.trades) >= 5:
            best_score  = score
            best_params = params

    results_df = _results_frame(rows, keys)
    log.info(f"Grid search: {len(rows)} combos tested. Best score: {best_score:.2f}")
    return best_params, best_score, results_df


def optimize_trail_params(
    df: pd.DataFrame,
    symbol: str,
    base_params=None,
    score_fn: Callable = _sharpe,
) -> tuple:
    """
    Grid search over TRAIL_GRID holding all other strategy params fixed.
    Returns (best_params, best_score, results_df).
    """
    from dataclasses import replace as dc_replace
    base = base_params or StrategyParams()
    keys, combos = _grid_combinations(TRAIL_GRID)

    rows = []
    best_score  = -np.inf
    best_params = None

    for combo in combos:
        kw = dict(zip(keys, combo))
        params = dc_replace(base, **kw)
        try:
            result = run_backtest(df, symbol, params=params)
            score  = score_fn(result)
            if not isinstance(score, (int, float)) or not math.isfinite(score):
                raise ValueError("objective score must be finite")
        except Exception as e:
            log.debug(f"Trail combo {kw} failed: {e}")
            continue
        rows.append({**kw, "score": score, "n_trades": len(result.trades)})
        if score > best_score and len(result.trades) >= 3:
            best_score  = score
            best_params = params

    results_df = _results_frame(rows, keys)
    log.info(f"Trail grid: {len(rows)} combos. Best score: {best_score:.2f}")
    return best_params, best_score, results_df


def walk_forward(
    df: pd.DataFrame,
    symbol: str,
    n_splits: int = 5,
    train_frac: float = 0.7,
    base_params: StrategyParams | None = None,
) -> list[dict]:
    """
    Split df into n_splits rolling windows, optimise in-sample,
    test out-of-sample. Returns list of OOS results.
    """
    if not isinstance(n_splits, int) or isinstance(n_splits, bool) or not 1 <= n_splits <= 52:
        raise ValueError("n_splits must be an integer between 1 and 52")
    if not isinstance(train_frac, (int, float)) or isinstance(train_frac, bool) \
            or not math.isfinite(train_frac) or not 0 < train_frac < 1:
        raise ValueError("train_frac must be finite and in (0, 1)")
    total = len(df)
    window = total // n_splits
    oos_results = []

    for i in range(n_splits):
        start = i * window
        end   = min(start + window, total)
        train_end = start + int((end - start) * train_frac)

        train_df = df.iloc[start:train_end]
        test_df  = df.iloc[train_end:end]

        if len(train_df) < 300 or len(test_df) < 50:
            continue

        log.info(f"Walk-forward fold {i+1}/{n_splits}: "
                 f"train {train_df.index[0].date()}→{train_df.index[-1].date()}, "
                 f"test  {test_df.index[0].date()}→{test_df.index[-1].date()}")

        best_p, best_s, _ = grid_search(train_df, symbol, base_params=base_params)
        if best_p is None:
            log.warning(f"No valid params found for fold {i+1}")
            continue

        oos = run_backtest(test_df, symbol, params=best_p)
        m   = oos.metrics()
        log.info(f"  OOS → {m}")
        oos_results.append({"fold": i + 1, "params": best_p, "metrics": m, "result": oos})

    return oos_results
