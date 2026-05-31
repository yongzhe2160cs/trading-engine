"""
Forward-test simulator.

Splits the dataset at a walk-forward boundary and validates that the
strategy behaves consistently on unseen data (no look-ahead bias check).

Usage:
  from backtest.forward_sim import run_forward_sim
  run_forward_sim(df, symbol)
"""

import pandas as pd
from backtest.engine import run_backtest
from backtest.optimizer import grid_search
from config.settings import StrategyParams, RiskParams
from utils.logger import get_logger

log = get_logger("forward_sim")


def run_forward_sim(
    df: pd.DataFrame,
    symbol: str,
    train_end_pct: float = 0.75,
    initial_equity: float = 10_000.0,
) -> dict:
    """
    Train on first train_end_pct of data, test on remainder.
    Returns comparison dict: {in_sample: metrics, out_sample: metrics, is_consistent: bool}
    """
    split = int(len(df) * train_end_pct)
    train = df.iloc[:split]
    test = df.iloc[split:]

    log.info("\nForward-test split:")
    log.info(
        f"  IN-SAMPLE  : {train.index[0].date()} → {train.index[-1].date()} ({len(train)} bars)"
    )
    log.info(
        f"  OUT-SAMPLE : {test.index[0].date()}  → {test.index[-1].date()}  ({len(test)} bars)"
    )

    # Optimise on training data
    best_p, best_s, _ = grid_search(train, symbol)
    if best_p is None:
        log.warning("No valid params found — using defaults")
        best_p = StrategyParams()

    log.info(
        f"  Best IS params: ema={best_p.ema_fast}/{best_p.ema_slow} "
        f"rsi_ob={best_p.rsi_ob} rsi_os={best_p.rsi_os} "
        f"atr_sl={best_p.atr_sl_mult} atr_tp={best_p.atr_tp_mult} "
        f"(Sharpe={best_s:.2f})"
    )

    is_result = run_backtest(train, f"{symbol} [IS]", best_p, RiskParams(), initial_equity)
    oos_result = run_backtest(test, f"{symbol} [OOS]", best_p, RiskParams(), initial_equity)

    is_m = is_result.metrics()
    oos_m = oos_result.metrics()

    # Consistency check: OOS must have positive PF and return
    def _float(m, key):
        v = m.get(key, "0%").replace("%", "")
        try:
            return float(v)
        except (ValueError, TypeError):
            return 0.0

    is_consistent = (
        oos_m.get("n_trades", 0) >= 1
        and _float(oos_m, "total_return") > 0
        and _float(oos_m, "max_drawdown") > -15.0  # max DD < 15%
    )

    log.info("\n  IN-SAMPLE  metrics : " + str(is_m))
    log.info("  OUT-SAMPLE metrics : " + str(oos_m))
    log.info(f"  [{'✓ CONSISTENT' if is_consistent else '✗ INCONSISTENT'}]")

    return {
        "params": best_p,
        "in_sample": is_m,
        "out_sample": oos_m,
        "is_consistent": is_consistent,
        "is_result": is_result,
        "oos_result": oos_result,
    }
