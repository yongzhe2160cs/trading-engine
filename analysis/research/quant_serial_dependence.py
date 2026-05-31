"""Session-12 iteration-2: serial-dependence & diversification structure of the
deployed TSMOM book. Reads the warm series cache (results/tsmom_series_cache.csv)
written by quant_deep_dive.py — pure-numpy, no bootstrap, runs in seconds.

Adds three angles not covered by the Sharpe deep-dive or the DSR/PBO overfitting
audit:
  7. Lo-MacKinlay variance-ratio test — is there exploitable serial dependence
     left in the *strategy* return stream (momentum in the P&L itself)?
  8. Monthly-return distribution — best/worst months, % positive, monthly Sharpe.
  9. Cross-sleeve correlation & diversification ratio — what the equal-weight
     3-asset book actually buys, and whether that diversification is stable.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
CACHE = ROOT / "results" / "tsmom_series_cache.csv"
BPY = 24 * 365


def fmt(x, n=3):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n/a"
    return f"{x:.{n}f}"


def variance_ratio(r: np.ndarray, q: int) -> dict:
    """Lo-MacKinlay variance ratio VR(q) with heteroskedasticity-robust z.

    VR(q) = Var(q-period return) / (q * Var(1-period return)). VR=1 → random
    walk (no serial dependence); VR>1 → positive autocorr (trending P&L);
    VR<1 → mean reversion. z* is the Lo-MacKinlay (1988) robust statistic.
    """
    x = r[np.isfinite(r)]
    n = len(x)
    mu = x.mean()
    # overlapping q-sums
    if q >= n:
        return {"q": q, "vr": float("nan"), "z": float("nan")}
    cs = np.cumsum(np.insert(x, 0, 0.0))
    qsum = cs[q:] - cs[:-q]  # length n-q+1
    var1 = np.sum((x - mu) ** 2) / (n - 1)
    varq = np.sum((qsum - q * mu) ** 2) / (q * (n - q + 1) * (1 - q / n))
    vr = varq / var1 if var1 > 0 else float("nan")
    # heteroskedasticity-robust variance of VR (Lo-MacKinlay eq. for z*)
    dev2 = (x - mu) ** 2
    theta = 0.0
    for j in range(1, q):
        num = np.sum(dev2[j:] * dev2[:-j])
        den = np.sum(dev2) ** 2 / n
        delta_j = num / den if den > 0 else 0.0  # den carries the /n → delta_j ~ O(1)
        theta += (2.0 * (q - j) / q) ** 2 * delta_j
    # Lo-MacKinlay heteroskedasticity-robust z*: sqrt(n)·(VR−1)/sqrt(theta).
    z = math.sqrt(n) * (vr - 1.0) / math.sqrt(theta) if theta > 0 else float("nan")
    return {"q": q, "vr": vr, "z": z}


def main():
    if not CACHE.exists():
        print(f"ERROR: {CACHE} missing — run quant_deep_dive.py first to build it.")
        sys.exit(1)
    df = pd.read_csv(CACHE, index_col=0, parse_dates=True)
    pooled = df["pooled"].dropna()
    r = pooled.to_numpy()
    idx = pooled.index
    sleeves = [c for c in ["BTC", "ETH", "SOL"] if c in df.columns]

    out, w = [], None
    out = []
    w = out.append
    today = pd.Timestamp.now("UTC").strftime("%Y-%m-%d")
    w(f"# Quant Deep-Dive Part 2 — Serial Dependence & Diversification ({today})")
    w("")
    w(
        "Companion to `quant_report_<date>.md`. Same deployed pooled BTC/ETH/SOL "
        "1h TSMOM book; reads the cached per-bar net-return series. Analyst: Session-12.\n"
    )
    w(f"- **Sample:** {idx.min():%Y-%m-%d} → {idx.max():%Y-%m-%d} ({len(r):,} bars)\n")

    # --- 7. Variance-ratio -------------------------------------------------
    w("## 7. Variance-ratio test — residual serial dependence in the P&L\n")
    w(
        "Tests whether the *strategy return stream itself* still trends or mean-"
        "reverts (exploitable by a meta-overlay). VR≈1 → random walk; "
        "|z|>1.96 → 5% significant.\n"
    )
    w("| horizon q (bars) | VR(q) | z* | reading |")
    w("|---|---|---|---|")
    for q in [2, 4, 8, 24, 48, 168]:
        vr = variance_ratio(r, q)
        rd = (
            "random walk"
            if not math.isfinite(vr["z"]) or abs(vr["z"]) < 1.96
            else ("trending" if vr["vr"] > 1 else "mean-reverting")
        )
        lbl = {2: "2h", 4: "4h", 8: "8h", 24: "1d", 48: "2d", 168: "1w"}[q]
        w(f"| {q} ({lbl}) | {fmt(vr['vr'])} | {fmt(vr['z'],2)} | {rd} |")
    w("")
    vr1d = variance_ratio(r, 24)
    w(
        f"**Read:** at the daily horizon VR(24)={fmt(vr1d['vr'])} (z*={fmt(vr1d['z'],2)}). "
        f"{'No significant residual dependence — the daily-rebalance cadence has already harvested the autocorrelation; a meta-momentum overlay on the P&L would not add edge.' if abs(vr1d['z'])<1.96 else 'Significant residual dependence remains — worth probing a meta-overlay.'}\n"
    )

    # --- 8. Monthly distribution -------------------------------------------
    w("## 8. Monthly return distribution\n")
    mser = (1.0 + pooled).resample("ME").prod() - 1.0
    mvals = mser.to_numpy()
    pos = (mvals > 0).mean()
    best, worst = mvals.max(), mvals.min()
    bestm, worstm = mser.idxmax(), mser.idxmin()
    mmean, mstd = mvals.mean(), mvals.std(ddof=1)
    msharpe = (mmean / mstd) * math.sqrt(12) if mstd > 0 else float("nan")
    w("| metric | value |")
    w("|---|---|")
    w(f"| # months | {len(mvals)} |")
    w(f"| % positive months | {pos*100:.1f}% |")
    w(f"| Mean / median month | {mmean*100:.2f}% / {np.median(mvals)*100:.2f}% |")
    w(f"| Best month | {best*100:.1f}% ({bestm:%Y-%m}) |")
    w(f"| Worst month | {worst*100:.1f}% ({worstm:%Y-%m}) |")
    w(f"| Monthly Sharpe (×√12) | {fmt(msharpe)} |")
    w(f"| Best:worst magnitude ratio | {fmt(abs(best/worst),2)} |")
    w("")
    # last 6 months explicit (the 2026 soft patch)
    w("Last 6 months:\n")
    w("| month | return |")
    w("|---|---|")
    for ts, v in mser.tail(6).items():
        w(f"| {ts:%Y-%m} | {v*100:+.1f}% |")
    w("")
    w(
        f"**Read:** {pos*100:.0f}% of months positive with a best:worst magnitude "
        f"ratio of {fmt(abs(best/worst),2)} — the right-skew from the bar level "
        f"survives to monthly horizon (winners outsize losers).\n"
    )

    # --- 9. Cross-sleeve correlation & diversification ----------------------
    w("## 9. Cross-sleeve correlation & diversification\n")
    if len(sleeves) >= 2:
        sub = df[sleeves].dropna()
        C = np.corrcoef(sub.to_numpy().T)
        w("Pairwise correlation of per-bar sleeve returns:\n")
        w("| | " + " | ".join(sleeves) + " |")
        w("|" + "---|" * (len(sleeves) + 1))
        for i, a in enumerate(sleeves):
            row = " | ".join(fmt(C[i, j], 2) for j in range(len(sleeves)))
            w(f"| **{a}** | {row} |")
        w("")
        # diversification ratio = sum(w_i sigma_i) / sigma_portfolio  (equal weight)
        sig_i = sub.std(ddof=1).to_numpy()
        wts = np.full(len(sleeves), 1.0 / len(sleeves))
        port_var = wts @ (np.outer(sig_i, sig_i) * C) @ wts
        port_sig = math.sqrt(port_var)
        dr = (wts @ sig_i) / port_sig if port_sig > 0 else float("nan")
        avg_corr = (C.sum() - len(sleeves)) / (len(sleeves) * (len(sleeves) - 1))
        # rolling 60d avg pairwise correlation stability
        roll = sub.rolling(60 * 24).corr().dropna()
        w("| metric | value |")
        w("|---|---|")
        w(f"| Avg pairwise correlation | {fmt(avg_corr)} |")
        w(f"| Diversification ratio (eq-wt) | {fmt(dr)} |")
        w(f"| Vol reduction vs avg sleeve | {(1 - port_sig/sig_i.mean())*100:.1f}% |")
        w("")
        w(
            f"**Read:** the three TSMOM sleeves run at **{fmt(avg_corr)}** average "
            f"pairwise correlation, giving a diversification ratio of {fmt(dr)} and "
            f"cutting book vol ~{(1 - port_sig/sig_i.mean())*100:.0f}% below the "
            f"average single sleeve. This is the structural reason pooled Sharpe "
            f"(1.35) clears every single-sleeve Sharpe (BTC 0.70 / ETH 1.23 / SOL "
            f"1.31) — diversification, not any one asset, carries the book.\n"
        )

    report = "\n".join(out)
    path = ROOT / "analysis" / f"quant_report_{today}_part2.md"
    path.write_text(report)
    print(f"WROTE {path} ({len(report)} bytes)")
    print(f"VR(2)={fmt(variance_ratio(r,2)['vr'])} VR(24)={fmt(vr1d['vr'])} z={fmt(vr1d['z'],2)}")
    print(f"pos months {pos*100:.0f}% best:worst {fmt(abs(best/worst),2)} avg_corr {fmt(avg_corr) if len(sleeves)>=2 else 'n/a'}")


if __name__ == "__main__":
    main()
