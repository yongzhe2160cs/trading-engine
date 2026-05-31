"""R21: Does the TSMOM edge concentrate at a particular bar frequency?

All prior work uses 1h bars (lb=720 = 30d). Resample BTC/ETH/SOL to 4h and 12h
and run the SAME 30-day-lookback TSMOM (lookback in bars scaled to keep ~30d
horizon, vol_window ~14d, daily-equivalent rebalance). If a coarser frequency
earns materially more, the 1h choice is suboptimal; if not, 1h is confirmed.
Costs scaled per-trade (same 10.5bp round trip). 6-mo OOS.

Run: .venv/bin/python3 analysis/research/research_timeframe.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _harness import load_data, ann_sharpe, oos_cutoff, sig
from strategy.tsmom import TsmomParams, tsmom_net_returns


def resample(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    o = df["open"].resample(rule).first()
    h = df["high"].resample(rule).max()
    l = df["low"].resample(rule).min()
    c = df["close"].resample(rule).last()
    v = df["volume"].resample(rule).sum()
    return pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "volume": v}).dropna()


def main():
    data = load_data()
    print("=== R21: Multi-timeframe momentum (30d lookback, vary bar size) ===\n")
    # (rule, bars_per_day, bars_per_year)
    tfs = [("1h", 24, 24*365), ("4h", 6, 6*365), ("12h", 2, 2*365)]
    print(f"{'timeframe':<10}{'lookback(bars/~30d)':>20}{'FULL':>9}{'IS':>9}{'OOS':>9}")
    for rule, bpd, bpy in tfs:
        lb = 30 * bpd                 # ~30 day momentum horizon
        vw = 14 * bpd                 # ~14 day vol window
        reb = bpd                     # daily-equivalent rebalance
        p = TsmomParams(lookback=lb, vol_window=vw, target_vol=0.20, max_leverage=1.0,
                        rebalance=max(reb, 1), bars_per_year=bpy)
        nets = {}
        for s, df in data.items():
            d = df if rule == "1h" else resample(df, rule)
            nets[s] = tsmom_net_returns(d, p)
        bk = pd.DataFrame(nets).mean(axis=1)
        cut = oos_cutoff(bk.index)
        a = bk[bk != 0]
        f = sig.annualised_sharpe(a, bpy)
        isr = sig.annualised_sharpe(bk[(bk.index < cut) & (bk != 0)], bpy)
        oosr = sig.annualised_sharpe(bk[(bk.index >= cut) & (bk != 0)], bpy)
        print(f"{rule:<10}{lb:>20}{f:>9.3f}{isr:>9.3f}{oosr:>9.3f}")


if __name__ == "__main__":
    main()
