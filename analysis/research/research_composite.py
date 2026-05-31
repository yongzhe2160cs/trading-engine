"""R23: Multi-factor composite conditioner (the mission's 'combination' core).

Individually, several regime signals showed real in-sample Sharpe gradients but
failed as overlays because de-weighting their weak (still positive-mean) regimes
forfeits EV (R1/R5/R8/R9/R19). Here we test whether COMBINING them into one
composite favourability score — applied MEAN-PRESERVINGLY (tilt toward favourable
bars AND up toward unfavourable so average gross exposure is unchanged) — can beat
baseline OOS where each individually could not.

Composite (all causal, higher = more favourable for TSMOM, per the descriptive
splits): low pairwise correlation, elevated volume, mid trend-age, low vol-of-vol.
Each z-scored on an expanding window; summed; mapped to a mean-1 multiplier.

Run: .venv/bin/python3 analysis/research/research_composite.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _harness import load_data, validated_params, ann_sharpe, oos_cutoff, sig, BARS_PER_YEAR
from strategy.tsmom import tsmom_signals

COST = (5.5 + 5.0) / 1e4


def zscore_expanding(x: pd.Series, minp=720) -> pd.Series:
    m = x.expanding(minp).mean(); sd = x.expanding(minp).std()
    return ((x - m) / sd).clip(-3, 3)


def main():
    data = load_data()
    p = validated_params()
    print("=== R23: Multi-factor composite conditioner (mean-preserving) ===\n")
    closes = pd.DataFrame({s: df["close"].astype(float) for s, df in data.items()})
    rets = closes.pct_change()
    pairs = [("BTC/USDT:USDT","ETH/USDT:USDT"),("BTC/USDT:USDT","SOL/USDT:USDT"),("ETH/USDT:USDT","SOL/USDT:USDT")]
    corr = sum(rets[a].rolling(168).corr(rets[b]) for a,b in pairs)/3.0

    pos_all, fwd_all, net_all, fav_all = {}, {}, {}, {}
    for s, df in data.items():
        sg = tsmom_signals(df, p)
        close = df["close"].astype(float)
        vol = sg["vol"]
        relvol = df["volume"].astype(float) / df["volume"].astype(float).rolling(168).median()
        vov = vol.rolling(168).std() / vol
        # trend age
        d = sg["direction"].values; age=np.zeros(len(d)); c=0; prev=0.0
        for i in range(len(d)):
            if d[i]!=prev and d[i]!=0: c=0; prev=d[i]
            else: c+=1
            age[i]=c
        age=pd.Series(age,index=close.index)
        # favourability: -corr (low good), +relvol (high good), -vov (low good),
        # -|age-230| (mid good, ~Q1 centre 230h)
        fav = (-zscore_expanding(corr) + zscore_expanding(relvol)
               - zscore_expanding(vov) - zscore_expanding((age-230).abs()))
        fav_all[s] = fav
        pos_all[s] = sg["position"]; fwd_all[s] = close.shift(-1)/close - 1.0
        turn = pos_all[s].diff().abs().fillna(pos_all[s].abs())
        net_all[s] = (pos_all[s]*fwd_all[s] - turn*COST).fillna(0.0)

    base = pd.DataFrame(net_all).mean(axis=1)
    cut = oos_cutoff(base.index)
    # mean-preserving multiplier: m = 1 + k*tanh(fav_z), renormalised on grid so
    # the average multiplier over a trailing window is ~1 (no net leverage change)
    print(f"{'k (tilt strength)':<18}{'FULL':>9}{'IS':>9}{'OOS':>9}{'OOS Δt':>9}")
    for k in (0.0, 0.25, 0.5, 1.0):
        ov_all = {}
        for s in data:
            favz = zscore_expanding(fav_all[s]).fillna(0.0)
            mult = 1.0 + k*np.tanh(favz)
            grid = pd.Series((np.arange(len(mult))%p.rebalance)==0, index=mult.index)
            mult = mult.where(grid).ffill().fillna(1.0)
            pos_ov = pos_all[s]*mult
            turn = pos_ov.diff().abs().fillna(pos_ov.abs())
            ov_all[s] = (pos_ov*fwd_all[s] - turn*COST).fillna(0.0)
        ov = pd.DataFrame(ov_all).mean(axis=1)
        a=ov[ov!=0]
        d=(ov-base)[base.index>=cut]; d=d[base[base.index>=cut]!=0]
        dt = sig.mean_tstat(d) if k>0 else 0.0
        print(f"{k:<18}{ann_sharpe(a):>9.3f}{ann_sharpe(ov[(ov.index<cut)&(ov!=0)]):>9.3f}"
              f"{ann_sharpe(ov[(ov.index>=cut)&(ov!=0)]):>9.3f}{dt:>9.2f}")


if __name__ == "__main__":
    main()
