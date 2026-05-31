"""R27: Serial dependence / autocorrelation structure of TSMOM net returns.

Diagnostic study: what is the actual autocorrelation structure of the book's
net returns, and does it suggest any exploitable mean-reversion or momentum at
shorter lags that the current daily-rebalance misses?

Tests:
(A) ACF of net returns at lags 1–48h (1h and 2d): any significant
    autocorrelation that implies a faster signal?
(B) Ljung-Box portmanteau test on the full net-return series.
(C) Variance-ratio test (Lo-MacKinlay): is the series consistent with a random
    walk or does VR > 1 (momentum) or < 1 (mean-reversion) at short lags?

Run: .venv/bin/python3 analysis/research/research_serial_dependence.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _harness import load_data, validated_params, ann_sharpe, sig, BARS_PER_YEAR
from strategy.tsmom import tsmom_net_returns


def acf(x, nlags=48):
    n = len(x); xm = x - x.mean()
    c0 = np.dot(xm, xm) / n
    return [1.0] + [np.dot(xm[k:], xm[:-k]) / (n * c0) for k in range(1, nlags+1)]


def ljung_box(x, lags=48):
    n = len(x); ac = acf(x, nlags=lags)
    lb = n * (n + 2) * sum(ac[k]**2 / (n - k) for k in range(1, lags+1))
    pv = 1.0 - stats.chi2.cdf(lb, df=lags)
    return lb, pv


def variance_ratio(x, q):
    """Lo-MacKinlay variance ratio at holding period q (VR=1 → RW)."""
    n = len(x); nq = n // q
    x_tr = x[:nq*q]; mu = x_tr.mean()
    sig1sq = np.var(x_tr, ddof=1)
    xq = np.array([x_tr[i*q:(i+1)*q].sum() for i in range(nq)])
    sigqsq = np.var(xq, ddof=1) / q
    return sigqsq / sig1sq


def main():
    data = load_data()
    p = validated_params()
    print("=== R27: Serial dependence of TSMOM net returns ===\n")
    bk = pd.DataFrame({s: tsmom_net_returns(df, p) for s, df in data.items()}).mean(axis=1)
    bk_active = bk[bk != 0]
    x = bk_active.values

    print("(A) ACF at lags 1-12h and 24h/48h:")
    ac = acf(x, nlags=48)
    se = 1.0 / np.sqrt(len(x))  # approximate 2-sigma band
    print(f"   2σ band: ±{2*se:.4f}")
    for lag in [1, 2, 3, 4, 6, 12, 24, 48]:
        star = "*" if abs(ac[lag]) > 2*se else " "
        print(f"   lag {lag:>2}h: ACF = {ac[lag]:+.4f} {star}")

    print("\n(B) Ljung-Box test (H0: no autocorrelation up to lag 48):")
    lb, pv = ljung_box(x, lags=48)
    print(f"   LB stat={lb:.2f}  p={pv:.4f}  "
          f"{'significant: serial dependence present' if pv < 0.05 else 'not significant: consistent with white noise'}")

    print("\n(C) Variance-ratio test (VR=1 → random walk):")
    print(f"   {'q (bars)':>10}{'VR':>10}  interpretation")
    for q in [2, 4, 8, 24, 48, 168]:
        vr = variance_ratio(x, q)
        interp = "momentum" if vr > 1.05 else ("mean-rev" if vr < 0.95 else "≈RW")
        print(f"   {q:>10}{vr:>10.4f}  {interp}")


if __name__ == "__main__":
    main()
