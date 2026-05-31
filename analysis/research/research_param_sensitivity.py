"""R18: Vol-window & rebalance parameter sensitivity around the deployed config.

R17 showed lookback=720 is an isolated peak. Is the REST of the config
(vol_window=336, rebalance=24) also fragile, or a robust plateau? A robust
parameter shows smooth, gently-varying Sharpe across neighbours; a peak warns of
overfitting. Sweeps vol_window in {168,252,336,504,720} (lookback fixed 720) and
rebalance in {1,6,12,24,48} (vol_window fixed 336). FULL/OOS Sharpe.

Run: .venv/bin/python3 analysis/research/research_param_sensitivity.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _harness import load_data, validated_params, ann_sharpe, oos_cutoff
from strategy.tsmom import TsmomParams, tsmom_net_returns

B = validated_params().bars_per_year


def book(data, **kw):
    p = TsmomParams(lookback=kw.get("lookback", 720), vol_window=kw.get("vol_window", 336),
                    target_vol=0.20, max_leverage=1.0, rebalance=kw.get("rebalance", 24), bars_per_year=B)
    return pd.DataFrame({s: tsmom_net_returns(df, p) for s, df in data.items()}).mean(axis=1)


def line(bk):
    cut = oos_cutoff(bk.index)
    return ann_sharpe(bk[bk != 0]), ann_sharpe(bk[(bk.index >= cut) & (bk != 0)])


def main():
    data = load_data()
    print("=== R18: vol_window & rebalance sensitivity (lookback=720 fixed) ===\n")
    print("vol_window sweep (rebalance=24):")
    print(f"   {'vol_window':>11}{'FULL':>9}{'OOS':>9}")
    for vw in (168, 252, 336, 504, 720):
        f, o = line(book(data, vol_window=vw))
        star = "  <- deployed" if vw == 336 else ""
        print(f"   {vw:>11}{f:>9.3f}{o:>9.3f}{star}")
    print("\nrebalance sweep (vol_window=336):")
    print(f"   {'rebalance':>11}{'FULL':>9}{'OOS':>9}")
    for rb in (1, 6, 12, 24, 48):
        f, o = line(book(data, rebalance=rb))
        star = "  <- deployed" if rb == 24 else ""
        print(f"   {rb:>11}{f:>9.3f}{o:>9.3f}{star}")


if __name__ == "__main__":
    main()
