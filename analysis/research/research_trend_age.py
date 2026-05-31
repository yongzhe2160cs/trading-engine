"""R19: Trend-age / momentum-decay conditioning.

Does the time since the current trend began predict TSMOM returns? Behavioral
theory cuts both ways: very YOUNG trends (just flipped) may be noise/whipsaw,
while very OLD trends may be overextended and reversal-prone (momentum crashes).
We compute trend-age = bars since the last sign-flip of the 720h momentum
direction (causal), split the book's net returns by trend-age quartile, and test
filters that trade only mid-age trends. Net of cost, 6-mo OOS.

Run: .venv/bin/python3 analysis/research/research_trend_age.py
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


def trend_age(direction: pd.Series) -> pd.Series:
    """Bars since the last change in sign of direction (causal)."""
    d = direction.values
    age = np.zeros(len(d)); c = 0
    prev = 0.0
    for i in range(len(d)):
        if d[i] != prev and d[i] != 0:
            c = 0; prev = d[i]
        else:
            c += 1
        age[i] = c
    return pd.Series(age, index=direction.index)


def main():
    data = load_data()
    p = validated_params()
    print("=== R19: Trend-age / momentum-decay ===\n")
    pos_all, fwd_all, net_all, age_all = {}, {}, {}, {}
    for s, df in data.items():
        sg = tsmom_signals(df, p)
        close = df["close"].astype(float)
        pos_all[s] = sg["position"]; fwd_all[s] = close.shift(-1) / close - 1.0
        turn = pos_all[s].diff().abs().fillna(pos_all[s].abs())
        net_all[s] = (pos_all[s] * fwd_all[s] - turn * COST).fillna(0.0)
        age_all[s] = trend_age(sg["direction"])

    # pooled split by trend-age quartile (active bars)
    rows = []
    for s in data:
        active = pos_all[s].abs() > 1e-9
        for ts in net_all[s].index[active]:
            rows.append((net_all[s].loc[ts], age_all[s].loc[ts]))
    R = pd.DataFrame(rows, columns=["ret", "age"])
    R["q"] = pd.qcut(R["age"], 4, labels=False)
    print(f"{'age quartile (bars)':<22}{'n':>8}{'mean_bp':>9}{'sharpe':>9}{'HAC_t':>8}")
    for q in range(4):
        sub = R[R["q"] == q]
        lo = sub["age"].min(); hi = sub["age"].max()
        print(f"Q{q} [{lo:.0f}-{hi:.0f}h]".ljust(22) +
              f"{len(sub):>8}{sub['ret'].mean()*1e4:>8.2f}b{ann_sharpe(sub['ret']):>9.3f}"
              f"{sig.mean_tstat(sub['ret'].values):>8.2f}")

    # filter: skip the youngest quartile (whipsaw) — flat until trend matures
    base = pd.DataFrame(net_all).mean(axis=1)
    cut = oos_cutoff(base.index)
    age_thresh = R["age"].quantile(0.25)
    print(f"\nfilters (age threshold = {age_thresh:.0f}h = 25th pct):")
    for name, keep in [("skip-young (age>thr)", lambda a: a > age_thresh),
                       ("skip-old (age<75pct)", lambda a: a < R['age'].quantile(0.75))]:
        ov_all = {}
        for s in data:
            mask = keep(age_all[s]).astype(float)
            pos_ov = pos_all[s] * mask
            turn = pos_ov.diff().abs().fillna(pos_ov.abs())
            ov_all[s] = (pos_ov * fwd_all[s] - turn * COST).fillna(0.0)
        ov = pd.DataFrame(ov_all).mean(axis=1)
        b_oos = ann_sharpe(base[(base.index >= cut) & (base != 0)])
        o_oos = ann_sharpe(ov[(ov.index >= cut) & (ov != 0)])
        b_is = ann_sharpe(base[(base.index < cut) & (base != 0)])
        o_is = ann_sharpe(ov[(ov.index < cut) & (ov != 0)])
        d = (ov - base)[base.index >= cut]; d = d[base[base.index >= cut] != 0]
        print(f"   {name:<22} IS {b_is:+.3f}->{o_is:+.3f}  OOS {b_oos:+.3f}->{o_oos:+.3f}  "
              f"(OOS Δt {sig.mean_tstat(d):+.2f} p {sig.normal_two_sided_p(sig.mean_tstat(d)):.3f})")


if __name__ == "__main__":
    main()
