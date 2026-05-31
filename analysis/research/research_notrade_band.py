"""R14: No-trade band on the daily TSMOM rebalance (turnover-cost reduction).

Not an alpha overlay — an execution refinement. The daily-rebalanced book still
re-trades every day as the vol-target weight drifts, even when the signal hasn't
meaningfully changed. A no-trade band holds the existing position unless the new
target differs by more than `band` (in weight units), cutting turnover (and the
10.5bp round-trip cost) at the price of slightly staler positions. If the signal
is persistent, this is a near-free net-Sharpe win.

Tests several band widths vs the band=0 baseline: net Sharpe IS/OOS, avg
turnover, total cost drag. Causal (band applied sequentially on the rebalance
grid). 6-month OOS holdout.

Run: .venv/bin/python3 analysis/research/research_notrade_band.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _harness import load_data, validated_params, ann_sharpe, oos_cutoff, sig
from strategy.tsmom import tsmom_signals

COST = (5.5 + 5.0) / 1e4


def apply_band(target: pd.Series, band: float) -> pd.Series:
    """Hold the held position unless |target - held| > band. Sequential/causal."""
    t = target.values
    held = np.zeros_like(t)
    cur = 0.0
    for i in range(len(t)):
        if abs(t[i] - cur) > band:
            cur = t[i]
        held[i] = cur
    return pd.Series(held, index=target.index)


def book_for_band(data, p, band):
    nets, turns, costs = {}, [], []
    for s, df in data.items():
        sg = tsmom_signals(df, p)
        close = df["close"].astype(float)
        fwd = close.shift(-1) / close - 1.0
        pos = apply_band(sg["position"], band) if band > 0 else sg["position"]
        turn = pos.diff().abs().fillna(pos.abs())
        c = turn * COST
        nets[s] = (pos * fwd - c).fillna(0.0)
        turns.append(turn.mean()); costs.append(c.sum())
    return pd.DataFrame(nets).mean(axis=1), float(np.mean(turns)), float(np.sum(costs))


def main():
    data = load_data()
    p = validated_params()
    print("=== R14: No-trade band (turnover-cost reduction) ===\n")
    base, _, _ = book_for_band(data, p, 0.0)
    cut = oos_cutoff(base.index)
    print(f"{'band':>7}{'FULL':>9}{'IS':>9}{'OOS':>9}{'avg_turn':>10}{'cost_drag':>11}{'OOS Δt':>9}")
    for band in (0.0, 0.02, 0.05, 0.10, 0.15, 0.25):
        bk, turn, cost = book_for_band(data, p, band)
        a = bk[bk != 0]; isr = bk[(bk.index < cut) & (bk != 0)]; oosr = bk[(bk.index >= cut) & (bk != 0)]
        if band == 0:
            d_t = 0.0
        else:
            d = (bk - base)[base.index >= cut]; d = d[base[base.index >= cut] != 0]
            d_t = sig.mean_tstat(d)
        print(f"{band:>7.2f}{ann_sharpe(a):>9.3f}{ann_sharpe(isr):>9.3f}{ann_sharpe(oosr):>9.3f}"
              f"{turn:>10.4f}{cost:>11.3f}{d_t:>9.2f}")


if __name__ == "__main__":
    main()
