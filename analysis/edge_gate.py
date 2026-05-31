#!/usr/bin/env python3
"""
Edge gate — a programmatic go/no-go on whether a config has STATISTICALLY
SIGNIFICANT edge on real data, so nobody ships a no-edge strategy to live.

Method: split each symbol's history into N sequential folds, run a fixed config
(no per-fold tuning), collect the per-fold daily Sharpe, and test whether the
across-fold mean is distinguishable from zero. With few folds we use a simple
t-style ratio mean / (std / sqrt(k)); |t| >= 2 (~95%) is the bar to PASS. This
deliberately punishes high fold-to-fold variance and tiny trade counts — the
exact failure mode real-data testing exposed for the 1h EMA-crossover strategy.

CLI: python -m analysis.edge_gate --dir data/cache --folds 6
Returns exit code 0 if any symbol passes, 1 if none do (CI-friendly).
"""
from __future__ import annotations
import argparse
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import STRATEGY, RISK, SYMBOLS, TIMEFRAME
from data.csv_loader import load_multiple_csv
from backtest.engine import run_backtest

T_PASS = 2.0          # |t| threshold to call edge significant (~95%)
MIN_TRADES_PER_FOLD = 8  # folds thinner than this are too noisy to count


def validate_folds(folds: int) -> int:
    """Return a bounded fold count suitable for sequential validation."""
    if not isinstance(folds, int) or not 2 <= folds <= 52:
        raise ValueError("folds must be an integer between 2 and 52")
    return folds


def fold_count_arg(value: str) -> int:
    """Argparse adapter for bounded sequential fold counts."""
    try:
        return validate_folds(int(value))
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from e


def fold_sharpes(df, symbol, params=STRATEGY, folds=6, equity=10_000.0):
    """Per-fold sharpe_daily for folds that have a meaningful trade count."""
    folds = validate_folds(folds)
    n = len(df)
    bounds = [int(n * k / folds) for k in range(folds + 1)]
    out = []
    for i in range(folds):
        m = run_backtest(df.iloc[bounds[i]:bounds[i + 1]], symbol,
                         params=params, risk_params=RISK, initial_equity=equity).metrics()
        if "error" in m:
            continue
        n_tr = int(str(m["n_trades"]))
        if n_tr < MIN_TRADES_PER_FOLD:
            continue
        out.append(float(str(m["sharpe_daily"])))
    return out


def verdict_from_sharpes(sh: list[float], symbol: str = "") -> dict:
    """Pure significance verdict from a list of per-fold daily Sharpes.

    PASS only if the across-fold mean is positive AND its t-ratio
    mean/(std/sqrt(k)) >= T_PASS. High variance or a negative mean → FAIL;
    fewer than 2 usable folds → INSUFFICIENT."""
    if any(not math.isfinite(value) for value in sh):
        raise ValueError("Sharpe values must be finite")
    if len(sh) < 2:
        return {"symbol": symbol, "verdict": "INSUFFICIENT",
                "reason": f"only {len(sh)} folds with >= {MIN_TRADES_PER_FOLD} trades",
                "mean": None, "t": None, "n_folds": len(sh)}
    mean = statistics.mean(sh)
    std = statistics.pstdev(sh)
    se = std / (len(sh) ** 0.5) if std > 0 else float("inf")
    t = mean / se if se not in (0, float("inf")) else 0.0
    passed = mean > 0 and t >= T_PASS
    return {"symbol": symbol, "verdict": "PASS" if passed else "FAIL",
            "mean": round(mean, 2), "std": round(std, 2), "t": round(t, 2),
            "n_folds": len(sh), "positive": sum(1 for s in sh if s > 0)}


def gate(df, symbol, **kw) -> dict:
    return verdict_from_sharpes(fold_sharpes(df, symbol, **kw), symbol)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/cache")
    ap.add_argument("--symbols", nargs="+", default=SYMBOLS)
    ap.add_argument("--timeframe", default=TIMEFRAME)
    ap.add_argument("--folds", type=fold_count_arg, default=6)
    args = ap.parse_args()

    data = load_multiple_csv(args.dir, args.symbols, args.timeframe)
    if not data:
        print("No data loaded.")
        return 1

    print(f"\nEDGE GATE (rolling {args.folds}-fold, shipped config, "
          f"|t|>={T_PASS} to pass, >= {MIN_TRADES_PER_FOLD} trades/fold)\n" + "=" * 72)
    any_pass = False
    for sym, df in data.items():
        r = gate(df, sym, folds=args.folds)
        any_pass = any_pass or r["verdict"] == "PASS"
        extra = (f"mean={r['mean']:+} std={r.get('std')} t={r['t']} "
                 f"folds={r['n_folds']} pos={r.get('positive')}"
                 if r["mean"] is not None else r["reason"])
        print(f"  {sym:<16} {r['verdict']:<13} {extra}")
    print("=" * 72)
    print("RESULT:", "edge found on >= 1 symbol" if any_pass
          else "NO statistically significant edge — DO NOT deploy live")
    return 0 if any_pass else 1


if __name__ == "__main__":
    sys.exit(main())
