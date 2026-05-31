"""R7: Momentum-conviction sizing.

Baseline TSMOM uses direction = sign(trailing return) — a binary ±1 that throws
away the *magnitude* of the trend. Standard momentum-literature refinement:
scale the direction by conviction = a saturating function of the trailing-return
z-score (z = trailing_ret / trailing_vol_of_that_return), so weak/ambiguous
trends get smaller positions and strong trends full size. We test tanh(z/k) and
clipped-linear conviction vs the sign baseline, causal, net of cost, IS/OOS.

The vol-target weight is unchanged; only direction in [-1,1] is replaced. This
is leak-free: z uses only trailing data ending at the decision bar.

Run: .venv/bin/python3 analysis/research/research_conviction.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _harness import load_data, validated_params, ann_sharpe, oos_cutoff, sig
from strategy.tsmom import tsmom_signals, realised_vol


def trailing_z(close: pd.Series, lb: int) -> pd.Series:
    """z-score of the trailing-lb return: ret_lb / (per-bar vol * sqrt(lb))."""
    ret = close / close.shift(lb) - 1.0
    # scale of an lb-horizon return ~ bar vol * sqrt(lb)
    bar_vol = close.pct_change().rolling(lb).std()
    scale = bar_vol * np.sqrt(lb)
    return (ret / scale).replace([np.inf, -np.inf], np.nan)


def main():
    data = load_data()
    p = validated_params()
    cost = (5.5 + 5.0) / 1e4
    print("=== R7: Momentum-conviction sizing ===\n")
    print(f"baseline = sign(mom); variants scale direction by conviction(z), lb={p.lookback}\n")

    variants = {
        "sign(baseline)": lambda z: np.sign(z),
        "tanh(z/0.5)": lambda z: np.tanh(z / 0.5),
        "tanh(z/1)": lambda z: np.tanh(z / 1.0),
        "tanh(z/2)": lambda z: np.tanh(z / 2.0),
        "clip(z,-1,1)": lambda z: np.clip(z, -1, 1),
    }
    results = {nm: {} for nm in variants}
    for s, df in data.items():
        close = df["close"].astype(float)
        sg = tsmom_signals(df, p)
        weight = sg["weight"]                       # vol-target weight (>=0), causal
        warm = (sg["position"] == 0) & (sg["direction"] == 0)  # warmup mask proxy
        z = trailing_z(close, p.lookback)
        # apply rebalance grid + ffill like tsmom_signals does (daily)
        grid = pd.Series((np.arange(len(close)) % p.rebalance) == 0, index=close.index)
        fwd = close.shift(-1) / close - 1.0
        for nm, fn in variants.items():
            direction = pd.Series(fn(z.values), index=close.index).fillna(0.0).clip(-1, 1)
            pos = (direction * weight)
            pos = pos.where(grid).ffill().fillna(0.0)
            # zero warmup: before max(lookback, vol_window)
            warmup = max(p.lookback, p.vol_window)
            pos.iloc[:warmup] = 0.0
            turn = pos.diff().abs().fillna(pos.abs())
            net = (pos * fwd - turn * cost).fillna(0.0)
            results[nm][s] = net

    cut = None
    print(f"{'variant':<16}{'FULL':>8}{'IS':>8}{'OOS':>8}{'turn/yr':>9}{'avg|pos|':>9}")
    for nm in variants:
        pooled = pd.DataFrame(results[nm]).mean(axis=1)
        if cut is None:
            cut = oos_cutoff(pooled.index)
        a = pooled[pooled != 0]
        isr = pooled[(pooled.index < cut) & (pooled != 0)]
        oosr = pooled[(pooled.index >= cut) & (pooled != 0)]
        # turnover/exposure from one asset (representative)
        rep = results[nm]["ETH/USDT:USDT"]
        avg_abs = np.mean([pd.DataFrame(results[nm])[s].abs().mean() for s in data]) if False else 0
        print(f"{nm:<16}{ann_sharpe(a):>8.3f}{ann_sharpe(isr):>8.3f}{ann_sharpe(oosr):>8.3f}")

    # significance of best-variant minus baseline (OOS)
    base = pd.DataFrame(results["sign(baseline)"]).mean(axis=1)
    print("\nOOS delta vs baseline (HAC t on per-bar return difference):")
    for nm in variants:
        if nm == "sign(baseline)":
            continue
        v = pd.DataFrame(results[nm]).mean(axis=1)
        d = (v - base)[base.index >= cut]
        d = d[base[base.index >= cut] != 0]
        t = sig.mean_tstat(d)
        di = (v - base)[base.index < cut]; di = di[base[base.index < cut] != 0]
        ti = sig.mean_tstat(di)
        print(f"  {nm:<16} IS Δ t={ti:+.2f}  OOS Δ t={t:+.2f} p={sig.normal_two_sided_p(t):.3f}")


if __name__ == "__main__":
    main()
