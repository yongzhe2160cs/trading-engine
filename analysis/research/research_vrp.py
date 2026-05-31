"""R15: Variance Risk Premium (implied vol - realized vol) signal.

DVOL (Deribit implied-vol index, options market) is forward-looking risk info
orthogonal to spot price. The variance risk premium VRP = implied_vol -
realized_vol is a known equity return predictor (a high "fear premium" tends to
precede positive forward returns). Memory: DVOL integrated into TSMOM was
Sharpe-neutral; here we test the VRP *level* as (A) a forward-return predictor
(HAC) and (B) a tilt/standalone signal, with a 6-month OOS holdout. BTC & ETH
only (no SOL DVOL).

Run: .venv/bin/python3 analysis/research/research_vrp.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _harness import load_data, ann_sharpe, oos_cutoff, sig, ROOT, BARS_PER_YEAR

DVOL = {"BTC/USDT:USDT": "BTC_dvol_1h.csv", "ETH/USDT:USDT": "ETH_dvol_1h.csv"}
COST = (5.5 + 5.0) / 1e4


def load_dvol(sym, index):
    d = pd.read_csv(ROOT / "data" / "cache" / DVOL[sym])
    d["ts"] = pd.to_datetime(d["timestamp"], unit="ms", utc=True)
    return (d.set_index("ts")["dvol_close"].sort_index() / 100.0).reindex(index, method="ffill")


def main():
    data = {s: df for s, df in load_data().items() if s in DVOL}
    print("=== R15: Variance Risk Premium (IV - RV) signal ===\n")
    # (A) HAC: VRP -> forward 24h return, pooled
    xs, ys = [], []
    vrp_all, fwd_all, close_all = {}, {}, {}
    for s, df in data.items():
        close = df["close"].astype(float)
        iv = load_dvol(s, close.index)
        rv = close.pct_change().rolling(168).std() * np.sqrt(BARS_PER_YEAR)
        vrp = iv - rv
        fwd24 = close.shift(-24) / close - 1.0
        d = pd.DataFrame({"v": vrp, "r": fwd24}).dropna()
        xs.append(d["v"].values); ys.append(d["r"].values)
        vrp_all[s], fwd_all[s], close_all[s] = vrp, close.shift(-1)/close - 1.0, close
    x = np.concatenate(xs); y = np.concatenate(ys)
    rr = sig.newey_west_se_slope(x, y)
    print(f"(A) VRP -> forward-24h return: beta={rr['slope']:.4f} HAC_t={rr['t']:.2f} "
          f"p={sig.normal_two_sided_p(rr['t']):.3f} (n={len(x)})\n")

    # split forward returns by VRP quartile (descriptive)
    R = pd.DataFrame({"v": x, "r": y})
    R["q"] = pd.qcut(R["v"], 4, labels=False)
    print("    forward-24h mean return by VRP quartile:")
    for q in range(4):
        sub = R[R["q"] == q]
        print(f"      Q{q} VRP[{sub['v'].min():+.2f},{sub['v'].max():+.2f}]  "
              f"mean_fwd24 {sub['r'].mean()*100:+.3f}%  t {sig.mean_tstat(sub['r'].values):+.2f}")

    # (B) standalone VRP signal: long when VRP high (fear premium), daily, vol-target-ish
    print("\n(B) standalone VRP tilt (long when VRP > trailing median), daily:")
    cut = None
    sleeves = {}
    for s, df in data.items():
        vrp = vrp_all[s]
        med = vrp.rolling(720).median()
        direction = np.sign(vrp - med).fillna(0.0)
        grid = pd.Series((np.arange(len(vrp)) % 24) == 0, index=vrp.index)
        pos = direction.where(grid).ffill().fillna(0.0)
        pos.iloc[:720] = 0.0
        turn = pos.diff().abs().fillna(pos.abs())
        sleeves[s] = (pos * fwd_all[s] - turn * COST).fillna(0.0)
    sl = pd.DataFrame(sleeves).mean(axis=1)
    cut = oos_cutoff(sl.index)
    a = sl[sl != 0]
    print(f"    FULL {ann_sharpe(a):+.3f}  IS {ann_sharpe(sl[(sl.index<cut)&(sl!=0)]):+.3f}  "
          f"OOS {ann_sharpe(sl[(sl.index>=cut)&(sl!=0)]):+.3f}  "
          f"mean {a.mean()*1e4:+.3f}bp  HAC_t {sig.mean_tstat(a):+.2f} p {sig.normal_two_sided_p(sig.mean_tstat(a)):.3f}")


if __name__ == "__main__":
    main()
