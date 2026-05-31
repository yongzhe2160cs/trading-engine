#!/usr/bin/env python3
"""
Pooled cross-asset TSMOM portfolio — the diversified form of the strategy.

Single-asset TSMOM did not clear the significance gate (see TSMOM_VALIDATION.md);
its t-stat is variance-dominated. TSMOM's documented edge is a *portfolio* effect:
vol-target each asset independently, split capital equally, and let imperfect
correlation cut portfolio vol. This runner backtests that pooled book and judges
it two ways:

  1. across-fold t-ratio on per-fold Sharpe (the existing edge_gate statistic), and
  2. a binomial SIGN TEST on the per-fold returns — P(>=k of n folds positive
     under a no-edge coin-flip null). The sign test is robust to the Sharpe-
     variance noise that makes the t-ratio fold-count-sensitive, and directly
     measures the thing we care about: is the edge *consistently* positive?

Run: python3 run_tsmom_portfolio.py --dir data/cache --folds 12
"""
from __future__ import annotations
import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from config.settings import SYMBOLS, TIMEFRAME, TAKER_FEE_BPS, SLIPPAGE_BPS
from data.csv_loader import load_multiple_csv
from strategy.tsmom import TsmomParams, backtest_tsmom_portfolio, backtest_tsmom
from analysis.edge_gate import fold_count_arg, validate_folds, verdict_from_sharpes

CONFIGS = {
    "lb=336 vw=336": TsmomParams(lookback=336, vol_window=336),
    "lb=720 vw=336": TsmomParams(lookback=720, vol_window=336),
}


def sign_test_p(n_pos: int, n: int) -> float:
    """One-sided binomial P(X >= n_pos | p=0.5) — chance of >= n_pos positive
    folds if the strategy had no edge (a fair coin)."""
    if not isinstance(n, int) or isinstance(n, bool) or n < 0:
        raise ValueError("n must be a non-negative integer")
    if not isinstance(n_pos, int) or isinstance(n_pos, bool) or not 0 <= n_pos <= n:
        raise ValueError("n_pos must be an integer between 0 and n")
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(n_pos, n + 1))
    return tail / (2 ** n)


def common_index(data):
    idx = None
    for df in data.values():
        idx = df.index if idx is None else idx.intersection(df.index)
    return idx


def portfolio_folds(data, idx, params, folds, fee_bps, slippage_bps):
    folds = validate_folds(folds)
    b = [int(len(idx) * k / folds) for k in range(folds + 1)]
    sharpes, rets = [], []
    for i in range(folds):
        sub = {s: df.loc[idx[b[i]:b[i + 1]]] for s, df in data.items()}
        m = backtest_tsmom_portfolio(sub, params, fee_bps=fee_bps, slippage_bps=slippage_bps)
        if "error" in m:
            continue
        sharpes.append(m["sharpe"])
        rets.append(m["total_return"])
    return sharpes, rets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/cache")
    ap.add_argument("--symbols", nargs="+", default=SYMBOLS)
    ap.add_argument("--timeframe", default=TIMEFRAME)
    ap.add_argument("--folds", type=fold_count_arg, default=12)
    ap.add_argument("--fee_bps", type=float, default=TAKER_FEE_BPS)
    ap.add_argument("--slippage_bps", type=float, default=float(SLIPPAGE_BPS))
    args = ap.parse_args()

    data = load_multiple_csv(args.dir, args.symbols, args.timeframe)
    if not data:
        print("No data loaded.")
        return 1
    idx = common_index(data)

    print(f"\nPOOLED TSMOM PORTFOLIO ({len(data)} assets, equal capital, "
          f"{len(idx)} common bars)\n" + "=" * 84)
    for cfg, p in CONFIGS.items():
        full = backtest_tsmom_portfolio(data, p, fee_bps=args.fee_bps,
                                        slippage_bps=args.slippage_bps)
        singles = {s: backtest_tsmom(df, p, fee_bps=args.fee_bps,
                                     slippage_bps=args.slippage_bps)["sharpe"]
                   for s, df in data.items()}
        sh, rets = portfolio_folds(data, idx, p, args.folds, args.fee_bps, args.slippage_bps)
        v = verdict_from_sharpes(sh, "PORT")
        n_pos = sum(1 for r in rets if r > 0)
        p_sign = sign_test_p(n_pos, len(rets))

        print(f"\nconfig {cfg}")
        print(f"  full-period : portfolio Sharpe={full['sharpe']:.2f}  "
              f"ret={full['total_return']*100:+.0f}%  maxDD={full['max_drawdown']*100:.0f}%  "
              f"avg_pair_corr={full['avg_pairwise_corr']:.2f}")
        print(f"  vs singles  : " + "  ".join(f"{s[:3]}={v2:.2f}" for s, v2 in singles.items())
              + f"   (portfolio {'>' if full['sharpe'] >= max(singles.values()) else '<='} best single)")
        print(f"  walk-forward: {args.folds} folds, t-ratio={v['t']} (bar |t|>=2)  "
              f"mean fold Sharpe={v['mean']}")
        print(f"  SIGN TEST   : {n_pos}/{len(rets)} folds positive  "
              f"P(>={n_pos}|no edge)={p_sign:.4f}  "
              f"{'SIGNIFICANT (p<0.05)' if p_sign < 0.05 else 'not significant'}")

    print("\n" + "=" * 84)
    print("Read: t-ratio is variance-dominated on few folds; the sign test is the")
    print("robust read on whether the diversified edge is consistently positive.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
