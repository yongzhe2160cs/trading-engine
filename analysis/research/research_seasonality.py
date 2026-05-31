"""R22: Calendar seasonality of TSMOM returns (turn-of-month, day-of-week).

The weekend effect was refuted at the raw-return level (memory). Here we test
whether the *deployed book's net returns* have exploitable calendar structure:
turn-of-month (last/first trading days) and day-of-week. Descriptive means +
HAC t per bucket; a tradable filter only if a bucket is significantly negative
(worth sitting out). 6-mo OOS for any candidate.

Run: .venv/bin/python3 analysis/research/research_seasonality.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _harness import load_data, validated_params, ann_sharpe, oos_cutoff, sig, BARS_PER_YEAR
from strategy.tsmom import tsmom_net_returns


def main():
    data = load_data()
    p = validated_params()
    print("=== R22: Calendar seasonality of TSMOM net returns ===\n")
    bk = pd.DataFrame({s: tsmom_net_returns(df, p) for s, df in data.items()}).mean(axis=1)
    bk = bk[bk != 0]

    print("Day-of-week (0=Mon):")
    print(f"   {'dow':>4}{'n':>8}{'mean_bp':>10}{'HAC_t':>8}")
    for dow in range(7):
        sub = bk[bk.index.dayofweek == dow]
        print(f"   {dow:>4}{len(sub):>8}{sub.mean()*1e4:>9.2f}b{sig.mean_tstat(sub.values):>8.2f}")

    print("\nDay-of-month bucket:")
    dom = bk.index.day
    for name, mask in [("turn (1-3 & 28-31)", np.isin(dom, [1,2,3,28,29,30,31])),
                       ("mid (4-27)", (dom >= 4) & (dom <= 27))]:
        sub = bk[mask]
        print(f"   {name:<20} n={len(sub):>6} mean {sub.mean()*1e4:+.2f}bp  HAC_t {sig.mean_tstat(sub.values):+.2f}")

    print("\nMonth-of-year:")
    for m in range(1, 13):
        sub = bk[bk.index.month == m]
        print(f"   M{m:<2} n={len(sub):>5} mean {sub.mean()*1e4:+.2f}bp  Sharpe {ann_sharpe(sub):+.2f}  t {sig.mean_tstat(sub.values):+.2f}")


if __name__ == "__main__":
    main()
