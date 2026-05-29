#!/usr/bin/env python3
"""
Real-data backtest of delta-neutral funding-rate arbitrage on OKX funding.

Loads the funding-rate series saved by data/download_funding.py and runs the
delta-neutral harvest under a few fixed entry thresholds. Reports net APR,
Sharpe, exposure, cycle count, and a gross-funding vs transaction-cost breakdown.
Because the book is market-neutral the benchmark is zero (cash); any positive
risk-adjusted return is pure carry.

Run: python3 run_funding_compare.py --symbols BTC ETH SOL
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from data.download_funding import load_funding_csv
from strategy.funding_arb import (
    FundingArbParams, backtest_funding_arb, funding_apr,
)

CONFIGS = {
    "entry=0.5bp":      FundingArbParams(entry_rate=0.00005, exit_rate=0.00001, smooth=3),
    "entry=1bp":        FundingArbParams(entry_rate=0.0001,  exit_rate=0.00002, smooth=3),
    "entry=2bp":        FundingArbParams(entry_rate=0.0002,  exit_rate=0.00004, smooth=3),
    "1bp +10% borrow":  FundingArbParams(entry_rate=0.0001,  exit_rate=0.00002,
                                         smooth=3, spot_borrow_apr=0.10),
}


def _fmt(m: dict) -> str:
    return (f"apr={m['apr']*100:>7.2f}% sharpe={m['sharpe']:>7.2f} "
            f"ret={m['total_return']*100:>7.2f}% maxDD={m['max_drawdown']*100:>6.2f}% "
            f"expo={m['exposure']*100:>4.0f}% cyc={m['n_cycles']:>3} "
            f"gross={m['gross_funding']*100:>5.2f}% tcost={m['total_tcost']*100:>5.2f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", nargs="+", default=["BTC", "ETH", "SOL"])
    ap.add_argument("--equity", type=float, default=10_000.0)
    args = ap.parse_args()

    for base in args.symbols:
        try:
            f = load_funding_csv(base)
        except FileNotFoundError:
            print(f"{base}: no funding CSV — run data/download_funding.py first")
            continue
        print(f"\n{'='*120}\n{base}USDT funding | {f.index[0].date()}→{f.index[-1].date()} "
              f"({len(f)} settlements) | mean ≈ {funding_apr(f).mean()*100:.1f}% APR | "
              f"%>0: {(f > 0).mean()*100:.0f}%\n{'='*120}")
        for name, p in CONFIGS.items():
            m = backtest_funding_arb(f, p, initial_equity=args.equity)
            print(f"  {name:<16} {_fmt(m)}")


if __name__ == "__main__":
    main()
