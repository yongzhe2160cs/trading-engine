"""R6: Long/short asymmetry of TSMOM.

Crypto majors have a strong structural up-drift over 2021-2026. A trend-follower
that is symmetric long/short may be earning entirely on the long side while the
short side bleeds (shorting an up-drifting asset fights the carry/drift). If the
short sleeve adds nothing OOS, a LONG-ONLY book is a deployable simplification
(fewer borrow/funding costs, no short squeeze risk).

Decompose the validated book into long-only and short-only sleeves (mask the
position to >=0 / <=0 respectively, same sizing), compare Sharpe + per-year, and
test the short sleeve's mean return for significance. Causal, net of 10.5bp,
6-month OOS holdout.

Run: .venv/bin/python3 analysis/research/research_long_short.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _harness import load_data, validated_params, ann_sharpe, oos_cutoff, sig
from strategy.tsmom import tsmom_signals


def sleeve_returns(df, pos, cost):
    close = df["close"].astype(float)
    fwd = close.shift(-1) / close - 1.0
    turn = pos.diff().abs().fillna(pos.abs())
    return (pos * fwd - turn * cost).fillna(0.0)


def main():
    data = load_data()
    p = validated_params()
    cost = (5.5 + 5.0) / 1e4
    print("=== R6: Long/short asymmetry of TSMOM ===\n")

    both, longo, shorto = {}, {}, {}
    for s, df in data.items():
        sg = tsmom_signals(df, p)
        pos = sg["position"]
        both[s] = sleeve_returns(df, pos, cost)
        longo[s] = sleeve_returns(df, pos.clip(lower=0.0), cost)
        shorto[s] = sleeve_returns(df, pos.clip(upper=0.0), cost)
        # exposure split
        lf = (pos > 0).mean(); sf = (pos < 0).mean()
        print(f"{s}: long-bars {lf:.2f}  short-bars {sf:.2f}")

    B = pd.DataFrame(both).mean(axis=1)
    L = pd.DataFrame(longo).mean(axis=1)
    S = pd.DataFrame(shorto).mean(axis=1)
    cut = oos_cutoff(B.index)
    print()
    print(f"{'sleeve':<12}{'FULL Sh':>9}{'IS Sh':>9}{'OOS Sh':>9}{'mean_bp':>9}{'HAC_t':>8}{'p':>8}")
    for nm, ser in [("both", B), ("long-only", L), ("short-only", S)]:
        a = ser[ser != 0]
        isr = ser[(ser.index < cut) & (ser != 0)]
        oosr = ser[(ser.index >= cut) & (ser != 0)]
        t = sig.mean_tstat(a)
        print(f"{nm:<12}{ann_sharpe(a):>9.3f}{ann_sharpe(isr):>9.3f}{ann_sharpe(oosr):>9.3f}"
              f"{a.mean()*1e4:>8.2f}b{t:>8.2f}{sig.normal_two_sided_p(t):>8.3f}")

    # per-year sharpe of each sleeve
    print("\nPer-year Sharpe by sleeve:")
    yrs = sorted(set(B.index.year))
    print(f"{'sleeve':<12}" + "".join(f"{y:>8}" for y in yrs))
    for nm, ser in [("both", B), ("long", L), ("short", S)]:
        cells = []
        for y in yrs:
            sub = ser[(ser.index.year == y) & (ser != 0)]
            cells.append(f"{ann_sharpe(sub):>8.2f}" if len(sub) > 50 else f"{'·':>8}")
        print(f"{nm:<12}" + "".join(cells))

    # bootstrap CI on short-sleeve annualised Sharpe (is it distinguishable from 0?)
    sa = S[S != 0].values
    rep = sig.significance_report(sa, periods_per_year=24 * 365, n_boot=1000)
    print(f"\nShort sleeve: ann Sharpe {rep['sharpe_ann']:.3f}  "
          f"HAC t {rep['nw_t']:.2f}  p {rep['nw_p']:.3f}  "
          f"boot95 [{rep['boot_ci_low']:.3f}, {rep['boot_ci_high']:.3f}]  "
          f"P(Sharpe<=0)={rep['boot_p_sharpe_le_0']:.3f}")


if __name__ == "__main__":
    main()
