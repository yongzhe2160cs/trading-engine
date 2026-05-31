#!/usr/bin/env python3
"""
Walk-forward optimisation of trailing-stop parameters on synthetic BTC data.

Splits history into 4 folds, finds best (trail_be_r, trail_atr_mult) in-sample,
validates on out-of-sample, and prints a ranked heat-map of all combinations.

Usage:
    python run_trail_optimize.py [--days 365] [--folds 4] [--seed 42]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from run_dryrun import make_price_series
from backtest.engine import run_backtest
from backtest.optimizer import TRAIL_GRID, optimize_trail_params
from config.settings import StrategyParams, RESULTS_DIR
from analysis.edge_gate import fold_count_arg, validate_folds
from utils.logger import get_logger

log = get_logger("trail_opt")


def walk_forward_trail(
    df: pd.DataFrame,
    symbol: str,
    n_folds: int = 4,
    train_frac: float = 0.70,
) -> pd.DataFrame:
    n_folds = validate_folds(n_folds)
    total  = len(df)
    window = total // n_folds
    oos_rows = []

    for i in range(n_folds):
        start     = i * window
        end       = min(start + window, total)
        train_end = start + int((end - start) * train_frac)

        train_df = df.iloc[start:train_end]
        test_df  = df.iloc[train_end:end]

        if len(train_df) < 200 or len(test_df) < 50:
            continue

        log.info(f"Fold {i+1}/{n_folds}: "
                 f"train {train_df.index[0].date()}→{train_df.index[-1].date()}, "
                 f"test  {test_df.index[0].date()}→{test_df.index[-1].date()}")

        best_p, best_s, _ = optimize_trail_params(train_df, symbol)
        if best_p is None:
            log.warning(f"  No valid params in fold {i+1}")
            continue

        log.info(f"  IS best: trail_be_r={best_p.trail_be_r}, "
                 f"trail_atr_mult={best_p.trail_atr_mult}  (Sharpe={best_s:.2f})")

        oos = run_backtest(test_df, symbol, params=best_p)
        m   = oos.metrics()
        log.info(f"  OOS: return={m['total_return']}  sharpe={m['sharpe_daily']}  "
                 f"win={m['win_rate']}  trades={m['n_trades']}")

        oos_rows.append({
            "fold":           i + 1,
            "trail_be_r":     best_p.trail_be_r,
            "trail_atr_mult": best_p.trail_atr_mult,
            "is_sharpe":      best_s,
            "oos_return":     m["total_return"],
            "oos_sharpe":     m["sharpe_daily"],
            "oos_win_rate":   m["win_rate"],
            "oos_trades":     m["n_trades"],
        })

    return pd.DataFrame(oos_rows)


def full_grid_heatmap(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Run every (trail_be_r, trail_atr_mult) combo on the full dataset."""
    import itertools
    rows = []
    for be_r in TRAIL_GRID["trail_be_r"]:
        for atr_m in TRAIL_GRID["trail_atr_mult"]:
            p = StrategyParams(trail_be_r=be_r, trail_atr_mult=atr_m)
            try:
                r = run_backtest(df, symbol, params=p)
                m = r.metrics()
                rows.append({
                    "trail_be_r":     be_r,
                    "trail_atr_mult": atr_m,
                    "sharpe":         float(m["sharpe_daily"]),
                    "total_return":   m["total_return"],
                    "win_rate":       m["win_rate"],
                    "max_drawdown":   m["max_drawdown"],
                    "n_trades":       m["n_trades"],
                })
            except Exception as e:
                log.debug(f"  ({be_r},{atr_m}) failed: {e}")

    return pd.DataFrame(rows).sort_values("sharpe", ascending=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days",  type=int, default=365)
    ap.add_argument("--folds", type=fold_count_arg, default=4)
    ap.add_argument("--seed",  type=int, default=42)
    args = ap.parse_args()

    symbol = "BTC/USDT (synthetic)"
    log.info(f"Generating {args.days}-day synthetic BTC (seed={args.seed})…")
    df = make_price_series(days=args.days, seed=args.seed)

    # ── Full heatmap ─────────────────────────────────────────────────────
    log.info("\n── Full-dataset heatmap (all trail param combos) ──")
    heatmap = full_grid_heatmap(df, symbol)
    print("\n" + "=" * 70)
    print("  Trail Parameter Grid Search (full dataset)")
    print("=" * 70)
    print(heatmap.to_string(index=False))
    heatmap.to_csv(RESULTS_DIR / "trail_grid_heatmap.csv", index=False)

    best_row = heatmap.iloc[0]
    best_p   = StrategyParams(
        trail_be_r    = best_row["trail_be_r"],
        trail_atr_mult= best_row["trail_atr_mult"],
    )
    print(f"\n  → Best combo: trail_be_r={best_row['trail_be_r']}  "
          f"trail_atr_mult={best_row['trail_atr_mult']}  "
          f"Sharpe={best_row['sharpe']:.2f}")

    # ── Walk-forward validation ───────────────────────────────────────────
    log.info(f"\n── Walk-forward validation ({args.folds} folds) ──")
    wf_df = walk_forward_trail(df, symbol, n_folds=args.folds)

    if not wf_df.empty:
        print("\n" + "=" * 70)
        print("  Walk-Forward OOS Results")
        print("=" * 70)
        print(wf_df.to_string(index=False))
        wf_df.to_csv(RESULTS_DIR / "trail_wfo_results.csv", index=False)

        sharpes = wf_df["oos_sharpe"].astype(float)
        print(f"\n  OOS Sharpe: mean={sharpes.mean():.2f}  "
              f"std={sharpes.std():.2f}  "
              f"positive={( sharpes > 0).sum()}/{len(sharpes)} folds")

        # Frequency of best params across folds
        freq = (
            wf_df.groupby(["trail_be_r", "trail_atr_mult"])
            .size()
            .sort_values(ascending=False)
        )
        print(f"\n  Most-selected trail params across folds:")
        print(freq.head(5).to_string())

    print("\n  CSV files saved to results/")
    print("=" * 70)


if __name__ == "__main__":
    main()
