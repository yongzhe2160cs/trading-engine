"""R5: Vol-of-vol (VoV) signal.

Vol-targeting normalises the *level* of volatility but not its *stability*. A
rapidly-changing vol (high vol-of-vol = rolling std of realised vol) marks an
unstable regime where the vol estimate used for sizing is stale and trend
breaks are more likely. Hypothesis: de-risk TSMOM when VoV is high.

Tests: (1) per-VoV-quartile Sharpe of the validated book, (2) HAC regression of
TSMOM fwd net return on causal VoV, (3) a de-risk overlay (expanding-rank,
no look-ahead) compared IS vs OOS.

Run: .venv/bin/python3 analysis/research/research_vol_of_vol.py
"""

from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _harness import load_data, validated_params, ann_sharpe, oos_cutoff, sig
from strategy.tsmom import tsmom_signals


def expanding_quartile_rank(x: pd.Series, min_periods: int = 720) -> pd.Series:
    r = x.expanding(min_periods=min_periods).apply(
        lambda w: (w.iloc[-1] > w.iloc[:-1]).mean() if len(w) > 1 else np.nan, raw=False
    )
    return (r * 4).clip(0, 3.999)


def main():
    data = load_data()
    p = validated_params()
    cost = (5.5 + 5.0) / 1e4
    VOV_WIN = 168  # rolling window for std-of-vol (7d)
    print(f"=== R5: Vol-of-vol signal (VoV window={VOV_WIN}h) ===\n")

    # build per-asset: position, fwd, net, causal VoV
    pos_all, fwd_all, net_all, vov_all = {}, {}, {}, {}
    for s, df in data.items():
        close = df["close"].astype(float)
        sg = tsmom_signals(df, p)
        pos = sg["position"]
        vol = sg["vol"]  # annualised realised vol (causal)
        vov = vol.rolling(VOV_WIN).std()  # vol-of-vol (causal)
        # normalise VoV by vol level so it's a *relative* instability measure
        vov_rel = (vov / vol).replace([np.inf, -np.inf], np.nan)
        fwd = close.shift(-1) / close - 1.0
        turn = pos.diff().abs().fillna(pos.abs())
        net = (pos * fwd - turn * cost).fillna(0.0)
        pos_all[s] = pos
        fwd_all[s] = fwd
        net_all[s] = net
        vov_all[s] = vov_rel

    # pool (net, VoV) over active bars
    rows = []
    for s in data:
        active = pos_all[s].abs() > 1e-9
        v = vov_all[s]
        for ts in net_all[s].index[active & v.notna()]:
            rows.append((net_all[s].loc[ts], v.loc[ts]))
    R = pd.DataFrame(rows, columns=["ret", "vov"])
    R["q"] = pd.qcut(R["vov"], 4, labels=False)
    print("Pooled TSMOM net-return Sharpe by VoV quartile (relative VoV = std(vol)/vol):")
    print(f"{'quartile':<9}{'n':>8}{'mean_bp':>10}{'sharpe':>9}{'HAC_t':>8}{'p':>8}")
    for q in range(4):
        sub = R[R["q"] == q]["ret"]
        t = sig.mean_tstat(sub)
        print(
            f"Q{q:<8}{len(sub):>8}{sub.mean()*1e4:>9.2f}b{ann_sharpe(sub):>9.3f}"
            f"{t:>8.2f}{sig.normal_two_sided_p(t):>8.3f}"
        )

    # HAC regression fwd-net ~ causal VoV level
    x = R["vov"].values
    y = R["ret"].values
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    rr = sig.newey_west_se_slope(x, y)
    print(
        f"\nHAC slope net~VoV: beta={rr['slope']:.5f} t={rr['t']:.2f} "
        f"p={sig.normal_two_sided_p(rr['t']):.3f}"
    )

    # de-risk overlay: scale to 0.5x when causal VoV in top quartile
    base_all, ov_all = {}, {}
    for s in data:
        qr = expanding_quartile_rank(vov_all[s])
        mult = pd.Series(1.0, index=vov_all[s].index)
        mult[qr >= 3] = 0.5
        pos = pos_all[s]
        fwd = fwd_all[s]
        pos_ov = pos * mult.reindex(pos.index).fillna(1.0)

        def net_of(pp):
            turn = pp.diff().abs().fillna(pp.abs())
            return (pp * fwd - turn * cost).fillna(0.0)

        base_all[s] = net_of(pos)
        ov_all[s] = net_of(pos_ov)
    base = pd.DataFrame(base_all).mean(axis=1)
    ov = pd.DataFrame(ov_all).mean(axis=1)
    cut = oos_cutoff(base.index)
    print()
    for label, mask in [
        ("FULL", slice(None)),
        ("IS ", base.index < cut),
        ("OOS", base.index >= cut),
    ]:
        b = base.loc[mask] if label != "FULL" else base
        o = ov.loc[mask] if label != "FULL" else ov
        print(
            f"{label}  baseline {ann_sharpe(b[b!=0]):+.3f}   VoV-derisk {ann_sharpe(o[o!=0]):+.3f}   "
            f"delta {ann_sharpe(o[o!=0])-ann_sharpe(b[b!=0]):+.3f}"
        )
    oosd = (ov - base)[base.index >= cut]
    oosd = oosd[base[base.index >= cut] != 0]
    t = sig.mean_tstat(oosd)
    print(f"\nOOS overlay-minus-baseline: HAC t={t:.2f} p={sig.normal_two_sided_p(t):.3f}")


if __name__ == "__main__":
    main()
