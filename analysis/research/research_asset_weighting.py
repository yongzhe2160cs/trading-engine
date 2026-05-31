"""R20: Asset-weighting scheme for the 3-asset TSMOM book.

The book equal-weights the per-asset TSMOM sleeves. Each sleeve already
vol-targets (20%), so equal-weight is ~risk-parity by construction. Does an
explicit causal inverse-vol weighting (or inverse-sleeve-return-vol) beat
equal-weight, or is it redundant double-counting? Tests FULL/IS/OOS Sharpe.

Run: .venv/bin/python3 analysis/research/research_asset_weighting.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _harness import load_data, validated_params, ann_sharpe, oos_cutoff, sig, BARS_PER_YEAR
from strategy.tsmom import tsmom_net_returns


def weighted(nets: dict, weights: pd.DataFrame) -> pd.Series:
    M = pd.DataFrame(nets)
    w = weights.reindex(M.index).reindex(columns=M.columns)
    w = w.div(w.sum(axis=1), axis=0)  # normalise to sum 1
    return (M * w).sum(axis=1)


def main():
    data = load_data()
    p = validated_params()
    print("=== R20: Asset-weighting scheme ===\n")
    nets = {s: tsmom_net_returns(df, p) for s, df in data.items()}
    closes = {s: df["close"].astype(float) for s, df in data.items()}
    idx = next(iter(nets.values())).index

    # equal weight
    eq = pd.DataFrame(1.0, index=idx, columns=list(nets))
    # inverse price-vol (causal 336h realized vol)
    ivol = pd.DataFrame({s: 1.0 / (closes[s].pct_change().rolling(336).std()) for s in nets})
    # inverse sleeve-return vol (causal 720h vol of the sleeve net returns)
    isleeve = pd.DataFrame({s: 1.0 / (nets[s].rolling(720).std() + 1e-9) for s in nets})

    cut = oos_cutoff(idx)
    print(f"{'scheme':<22}{'FULL':>9}{'IS':>9}{'OOS':>9}")
    for nm, w in [("equal-weight", eq), ("inverse price-vol", ivol),
                  ("inverse sleeve-vol", isleeve)]:
        bk = weighted(nets, w).fillna(0.0)
        a = bk[bk != 0]
        print(f"{nm:<22}{ann_sharpe(a):>9.3f}"
              f"{ann_sharpe(bk[(bk.index<cut)&(bk!=0)]):>9.3f}"
              f"{ann_sharpe(bk[(bk.index>=cut)&(bk!=0)]):>9.3f}")
    # significance of best-vs-equal OOS
    eq_bk = weighted(nets, eq).fillna(0.0)
    iv_bk = weighted(nets, ivol).fillna(0.0)
    d = (iv_bk - eq_bk)[eq_bk.index >= cut]; d = d[eq_bk[eq_bk.index >= cut] != 0]
    print(f"\ninverse-vol minus equal (OOS): HAC t={sig.mean_tstat(d):+.2f} "
          f"p={sig.normal_two_sided_p(sig.mean_tstat(d)):.3f}")


if __name__ == "__main__":
    main()
