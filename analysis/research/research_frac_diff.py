"""R26: Fractional differentiation (I(d)) momentum signal.

Advances in Financial Machine Learning (López de Prado 2018): instead of taking
log-returns (I(1) → fully differenced, destroys price memory) or using raw price
(I(0) → non-stationary), fractionally differentiate with d ∈ (0,1) to achieve
stationarity while preserving the long-memory that predicts future returns.

Here we compute the fracdiff series X_t = Δ^d price and use sign(X_t - lag)
as the TSMOM direction signal, replacing the trailing-return sign. Test d ∈
{0.2, 0.4, 0.5, 0.7, 1.0}. Vol-target sizing unchanged. Net of cost, IS/OOS.

Run: .venv/bin/python3 analysis/research/research_frac_diff.py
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


def frac_diff_weights(d: float, threshold: float = 1e-5) -> np.ndarray:
    """Compute fractional differencing weights w_k = C(d,k)/k! up to threshold."""
    w = [1.0]; k = 1
    while True:
        w.append(-w[-1] * (d - k + 1) / k)
        if abs(w[-1]) < threshold:
            break
        k += 1
    return np.array(w[::-1])  # oldest to newest


def frac_diff(series: pd.Series, d: float, threshold: float = 1e-5) -> pd.Series:
    """Apply fractional differentiation causally (no look-ahead)."""
    w = frac_diff_weights(d, threshold)
    width = len(w)
    x = series.values.astype(float)
    out = np.full(len(x), np.nan)
    for i in range(width - 1, len(x)):
        out[i] = np.dot(w, x[i - width + 1: i + 1])
    return pd.Series(out, index=series.index)


def main():
    data = load_data()
    p = validated_params()
    print("=== R26: Fractional differencing (I(d)) momentum signal ===\n")
    print(f"baseline = sign(trailing-720h return) × vol-target weight\n")
    print(f"{'d':>6}{'FULL':>9}{'IS':>9}{'OOS':>9}{'OOS Δt':>9}")
    base_bk = None
    cut = None
    # first run baseline (d=1.0 should approximate regular differencing)
    for d in (0.0, 0.2, 0.4, 0.5, 0.7, 1.0):
        nets = {}
        for s, df in data.items():
            close = df["close"].astype(float)
            sg = tsmom_signals(df, p)
            weight = sg["weight"]
            if d == 0.0:
                # baseline: use original TSMOM direction
                pos = sg["position"]
            else:
                fd = frac_diff(np.log(close), d)
                direction = np.sign(fd - fd.shift(p.lookback)).fillna(0.0)
                grid = pd.Series((np.arange(len(close)) % p.rebalance) == 0, index=close.index)
                pos = (direction * weight).where(grid).ffill().fillna(0.0)
                warmup = max(p.lookback, p.vol_window, len(frac_diff_weights(d)))
                pos.iloc[:warmup] = 0.0
            fwd = close.shift(-1) / close - 1.0
            turn = pos.diff().abs().fillna(pos.abs())
            nets[s] = (pos * fwd - turn * COST).fillna(0.0)
        bk = pd.DataFrame(nets).mean(axis=1)
        if cut is None:
            cut = oos_cutoff(bk.index)
            base_bk = bk.copy()
        a = bk[bk != 0]
        isr = bk[(bk.index < cut) & (bk != 0)]
        oosr = bk[(bk.index >= cut) & (bk != 0)]
        if d == 0.0:
            dt = 0.0
        else:
            dlt = (bk - base_bk)[bk.index >= cut]
            dlt = dlt[base_bk[base_bk.index >= cut] != 0]
            dt = sig.mean_tstat(dlt)
        print(f"{d:>6.1f}{ann_sharpe(a):>9.3f}{ann_sharpe(isr):>9.3f}"
              f"{ann_sharpe(oosr):>9.3f}{dt:>9.2f}")


if __name__ == "__main__":
    main()
