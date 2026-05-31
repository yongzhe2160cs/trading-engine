"""R13: Market-neutral residual-momentum sleeve.

Cross-sectional momentum (XSMOM) was refuted (just market beta). A distinct idea:
beta-neutralise each asset vs the equal-weight crypto market (causal rolling
beta), then apply time-series momentum to the *residual* (idiosyncratic) return.
This trades asset-specific trend with the shared market factor hedged out — a
genuinely different return stream that could diversify the (beta-loaded) TSMOM
book.

Tests standalone Sharpe of the residual-momentum sleeve, its correlation to the
TSMOM book, and the combined-book Sharpe IS/OOS. Causal, net of cost, 6-mo OOS.

Run: .venv/bin/python3 analysis/research/research_residual_mom.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _harness import load_data, validated_params, ann_sharpe, oos_cutoff, sig, BARS_PER_YEAR
from strategy.tsmom import tsmom_net_returns

BETA_WIN = 336
LB = 720
VOLW = 336
COST = (5.5 + 5.0) / 1e4


def main():
    data = load_data()
    p = validated_params()
    print("=== R13: Market-neutral residual-momentum sleeve ===\n")
    rets = pd.DataFrame({s: df["close"].astype(float).pct_change() for s, df in data.items()})
    mkt = rets.mean(axis=1)

    resid_sleeve = {}
    for s in data:
        r = rets[s]
        # causal rolling beta of asset on market
        cov = r.rolling(BETA_WIN).cov(mkt)
        var = mkt.rolling(BETA_WIN).var()
        beta = (cov / var).clip(-3, 3)
        resid = r - beta * mkt                      # idiosyncratic return
        # TSMOM on residual: trailing-LB residual momentum (sum), sign, vol-target
        mom = resid.rolling(LB).sum()
        direction = np.sign(mom).fillna(0.0)
        rvol = resid.rolling(VOLW).std() * np.sqrt(BARS_PER_YEAR)
        weight = (0.20 / rvol).clip(upper=1.0).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        grid = pd.Series((np.arange(len(r)) % 24) == 0, index=r.index)
        pos = (direction * weight).where(grid).ffill().fillna(0.0)
        pos.iloc[:max(LB, VOLW, BETA_WIN)] = 0.0
        # sleeve earns the NEXT-bar residual return on the position (beta-hedged)
        resid_fwd = resid.shift(-1)
        turn = pos.diff().abs().fillna(pos.abs())
        resid_sleeve[s] = (pos * resid_fwd - turn * COST).fillna(0.0)

    sleeve = pd.DataFrame(resid_sleeve).mean(axis=1)
    tsmom = pd.DataFrame({s: tsmom_net_returns(df, p) for s, df in data.items()}).mean(axis=1)
    common = sleeve.index.intersection(tsmom.index)
    sleeve, tsmom = sleeve.loc[common], tsmom.loc[common]
    cut = oos_cutoff(tsmom.index)

    a = sleeve[sleeve != 0]
    print("residual-momentum sleeve standalone:")
    print(f"   FULL {ann_sharpe(a):+.3f}  IS {ann_sharpe(sleeve[(sleeve.index<cut)&(sleeve!=0)]):+.3f}  "
          f"OOS {ann_sharpe(sleeve[(sleeve.index>=cut)&(sleeve!=0)]):+.3f}  "
          f"mean {a.mean()*1e4:+.3f}bp  HAC_t {sig.mean_tstat(a):+.2f} p {sig.normal_two_sided_p(sig.mean_tstat(a)):.3f}")
    print(f"   corr(residual-mom, tsmom) = {tsmom[tsmom!=0].corr(sleeve[tsmom!=0]):+.3f}")
    print("\ncombined TSMOM + w*residual-mom:")
    for w in (0.0, 0.25, 0.5, 1.0):
        comb = tsmom + w * sleeve
        print(f"   w={w:<4} FULL {ann_sharpe(comb[comb!=0]):+.3f}  "
              f"IS {ann_sharpe(comb[(comb.index<cut)&(comb!=0)]):+.3f}  "
              f"OOS {ann_sharpe(comb[(comb.index>=cut)&(comb!=0)]):+.3f}")


if __name__ == "__main__":
    main()
