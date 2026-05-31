#!/usr/bin/env python3
"""
Honest real-data config comparison with a chronological IS/OOS split.

For each symbol and each FIXED config (no grid search → no overfitting), run the
backtest on the in-sample (first --is_pct) and out-of-sample (remainder) slices
and print sharpe_daily / return / trades / exposure side by side. The point is
to see which config GENERALISES, not which one wins in-sample.

Run: python run_real_compare.py --dir data/cache
"""
from __future__ import annotations
import argparse
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from config.settings import STRATEGY, RISK, SYMBOLS, TIMEFRAME
from data.csv_loader import load_multiple_csv
from backtest.engine import run_backtest
from analysis.edge_gate import validate_folds

CONFIGS = {
    # Baseline long-only, crossover entry, shipped exit stack.
    "cross | shipped exit":   {},
    # Trend-STATE entry (participate while the trend holds) + shipped exit.
    "state | shipped exit":   {"entry_mode": "state"},
    # Trend-state entry + trail-ride exit (let winners run): the full
    # trend-following design that the under-participation diagnosis points to.
    "state | trail-ride":     {"entry_mode": "state", "partial_tp_enable": False,
                               "atr_tp_mult": 20.0, "trail_be_r": 1.0},
    "state | trail-ride be2": {"entry_mode": "state", "partial_tp_enable": False,
                               "atr_tp_mult": 20.0, "trail_be_r": 2.0},
    # No-ADX trend-state to maximise participation.
    "state no_adx | trail-ride": {"entry_mode": "state", "adx_filter": False,
                                  "partial_tp_enable": False, "atr_tp_mult": 20.0,
                                  "trail_be_r": 1.0},
}


def _row(m: dict) -> str:
    if "error" in m:
        return f"{'ERR: '+m['error']:>40}"
    return (f"ret={m['total_return']:>8} sharpeD={m['sharpe_daily']:>6} "
            f"maxDD={m['max_drawdown']:>8} n={m['n_trades']:>3} expo={m['exposure']:>5}")


def rolling_wfo(data, n_folds, equity):
    """Split each symbol's history into n_folds equal sequential windows and run
    the SHIPPED default config (no per-fold tuning) on each. Reports sharpe_daily
    per fold + the across-fold mean/std → an honest read on stability, not a
    single lucky/unlucky split."""
    import statistics
    n_folds = validate_folds(n_folds)
    for sym, df in data.items():
        bounds = [int(len(df) * k / n_folds) for k in range(n_folds + 1)]
        print(f"\n{'='*90}\n{sym}  rolling WFO ({n_folds} folds, shipped default config)\n{'='*90}")
        sharpes = []
        for i in range(n_folds):
            sl = df.iloc[bounds[i]:bounds[i + 1]]
            m = run_backtest(sl, sym, params=STRATEGY, risk_params=RISK,
                             initial_equity=equity).metrics()
            if "error" in m:
                print(f"  fold {i+1}: {m['error']}")
                continue
            sd = float(str(m["sharpe_daily"]))
            sharpes.append(sd)
            print(f"  fold {i+1} {sl.index[0].date()}→{sl.index[-1].date()}: "
                  f"ret={m['total_return']:>8} sharpeD={m['sharpe_daily']:>6} "
                  f"n={m['n_trades']:>3} expo={m['exposure']:>5}")
        if len(sharpes) > 1:
            mean = statistics.mean(sharpes)
            sd = statistics.pstdev(sharpes)
            pos = sum(1 for s in sharpes if s > 0)
            print(f"  → sharpeD across folds: mean={mean:+.2f} std={sd:.2f} "
                  f"positive={pos}/{len(sharpes)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/cache")
    ap.add_argument("--symbols", nargs="+", default=SYMBOLS)
    ap.add_argument("--timeframe", default=TIMEFRAME)
    ap.add_argument("--is_pct", type=float, default=0.70)
    ap.add_argument("--equity", type=float, default=10_000.0)
    ap.add_argument("--rolling", type=int, default=0,
                    help="N sequential folds: report the DEFAULT config's "
                         "sharpe_daily per fold (fixed params, no per-fold tuning)")
    args = ap.parse_args()

    data = load_multiple_csv(args.dir, args.symbols, args.timeframe)
    if not data:
        print("No data loaded.")
        return

    if args.rolling > 0:
        rolling_wfo(data, args.rolling, args.equity)
        return

    for sym, df in data.items():
        split = int(len(df) * args.is_pct)
        df_is, df_oos = df.iloc[:split], df.iloc[split:]
        print(f"\n{'='*100}\n{sym}  | IS {df_is.index[0].date()}→{df_is.index[-1].date()} "
              f"({len(df_is)})  | OOS {df_oos.index[0].date()}→{df_oos.index[-1].date()} ({len(df_oos)})\n{'='*100}")
        for name, ov in CONFIGS.items():
            strat = replace(STRATEGY, **ov) if ov else STRATEGY
            m_is = run_backtest(df_is, sym, params=strat, risk_params=RISK,
                                initial_equity=args.equity).metrics()
            m_oos = run_backtest(df_oos, sym, params=strat, risk_params=RISK,
                                 initial_equity=args.equity).metrics()
            print(f"  {name:<22}")
            print(f"      IS : {_row(m_is)}")
            print(f"      OOS: {_row(m_oos)}")


if __name__ == "__main__":
    main()
