"""R9: Volume-confirmed momentum.

Classic TA: a trend backed by rising volume is more reliable than a low-volume
drift. Does conditioning TSMOM on a volume signal add alpha? We split the book's
net returns by the trailing-relative volume at decision time (current vs trailing
median) and test a volume-confirmation overlay: full size when volume is
elevated (trend "confirmed"), reduced when volume is quiet. Causal, net of cost,
IS/OOS.

Run: .venv/bin/python3 analysis/research/research_volume_confirm.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _harness import load_data, validated_params, ann_sharpe, oos_cutoff, sig
from strategy.tsmom import tsmom_signals


def rel_volume(vol: pd.Series, window: int) -> pd.Series:
    """Current volume relative to its trailing median (causal). >1 = elevated."""
    med = vol.rolling(window).median()
    return (vol / med).replace([np.inf, -np.inf], np.nan)


def main():
    data = load_data()
    p = validated_params()
    cost = (5.5 + 5.0) / 1e4
    VWIN = 168
    print(f"=== R9: Volume-confirmed momentum (rel-vol window={VWIN}h) ===\n")

    pos_all, fwd_all, net_all, rv_all = {}, {}, {}, {}
    for s, df in data.items():
        close = df["close"].astype(float)
        sg = tsmom_signals(df, p)
        pos = sg["position"]
        fwd = close.shift(-1) / close - 1.0
        turn = pos.diff().abs().fillna(pos.abs())
        net = (pos * fwd - turn * cost).fillna(0.0)
        rv = rel_volume(df["volume"].astype(float), VWIN)
        pos_all[s], fwd_all[s], net_all[s], rv_all[s] = pos, fwd, net, rv

    # pool (net, rel-vol) on active bars; split by rel-vol quartile
    rows = []
    for s in data:
        active = pos_all[s].abs() > 1e-9
        rv = rv_all[s]
        for ts in net_all[s].index[active & rv.notna()]:
            rows.append((net_all[s].loc[ts], rv.loc[ts]))
    R = pd.DataFrame(rows, columns=["ret", "rv"])
    R["q"] = pd.qcut(R["rv"], 4, labels=False)
    print(f"{'rel-vol quartile':<18}{'n':>8}{'mean_bp':>9}{'sharpe':>9}{'HAC_t':>8}")
    for q in range(4):
        sub = R[R["q"] == q]["ret"]
        lo = R[R["q"] == q]["rv"].min(); hi = R[R["q"] == q]["rv"].max()
        print(f"Q{q} ({lo:.2f}-{hi:.2f})".ljust(18) +
              f"{len(sub):>8}{sub.mean()*1e4:>8.2f}b{ann_sharpe(sub):>9.3f}{sig.mean_tstat(sub):>8.2f}")

    # overlay A: full size when rv>1 (confirmed), 0.5x when rv<1 (quiet)
    # overlay B (contrarian): the opposite, in case quiet-drift is better
    # IMPORTANT: evaluate the volume multiplier ONLY on the daily rebalance grid
    # and forward-fill it — otherwise rv crossing its median hourly churns the
    # book every bar and the turnover cost (not the signal) drives the result.
    p_reb = p.rebalance
    for name, hi_mult, lo_mult in [("confirm(elevated=full)", 1.0, 0.5),
                                   ("fade(quiet=full)", 0.5, 1.0)]:
        ov_all = {}
        for s in data:
            rv = rv_all[s]
            grid = pd.Series((np.arange(len(rv)) % p_reb) == 0, index=rv.index)
            mult = pd.Series(np.where(rv > 1.0, hi_mult, lo_mult), index=rv.index)
            mult = mult.where(grid).ffill()  # only change on rebalance bars
            mult = mult.reindex(pos_all[s].index).fillna(1.0)
            pos_ov = pos_all[s] * mult
            turn = pos_ov.diff().abs().fillna(pos_ov.abs())
            ov_all[s] = (pos_ov * fwd_all[s] - turn * cost).fillna(0.0)
        ov = pd.DataFrame(ov_all).mean(axis=1)
        base = pd.DataFrame(net_all).mean(axis=1)
        cut = oos_cutoff(base.index)
        b_is = base[(base.index < cut) & (base != 0)]; b_oos = base[(base.index >= cut) & (base != 0)]
        o_is = ov[(ov.index < cut) & (ov != 0)]; o_oos = ov[(ov.index >= cut) & (ov != 0)]
        print(f"\n{name}:")
        print(f"  IS  {ann_sharpe(b_is):+.3f} -> {ann_sharpe(o_is):+.3f}   "
              f"OOS {ann_sharpe(b_oos):+.3f} -> {ann_sharpe(o_oos):+.3f}")
        d = (ov - base)[base.index >= cut]; d = d[base[base.index >= cut] != 0]
        t = sig.mean_tstat(d)
        print(f"  OOS delta HAC t={t:+.2f} p={sig.normal_two_sided_p(t):.3f}")


if __name__ == "__main__":
    main()
