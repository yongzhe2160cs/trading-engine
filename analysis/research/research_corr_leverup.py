"""R11: Correlation-conditional leverage-UP (exploit R8 the right way).

R8 found TSMOM Sharpe is 2.74 in the lowest correlation quartile vs ~0.4 in the
highest, but de-GROSSING high-corr bars didn't help (they're still positive-mean
— cutting them forfeits EV). The correct way to monetise a high-Sharpe regime is
to allocate MORE risk budget to it, not less to the rest. So: lever the book UP
(e.g. 1.5x) when causal correlation is in its bottom quartile (the high-Sharpe
regime), 1.0x otherwise, subject to a gross cap. This adds EV where the book is
most efficient instead of removing it where it's least.

Test several boost levels; report IS/OOS Sharpe + the HAC t on the OOS delta.

Run: .venv/bin/python3 analysis/research/research_corr_leverup.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _harness import load_data, validated_params, ann_sharpe, oos_cutoff, sig
from strategy.tsmom import tsmom_signals


def avg_pairwise_corr(rets, window):
    pairs = [("BTC/USDT:USDT", "ETH/USDT:USDT"), ("BTC/USDT:USDT", "SOL/USDT:USDT"),
             ("ETH/USDT:USDT", "SOL/USDT:USDT")]
    cs = [rets[a].rolling(window).corr(rets[b]) for a, b in pairs]
    return sum(cs) / len(cs)


def expanding_quartile_rank(x, min_periods=720):
    r = x.expanding(min_periods=min_periods).apply(
        lambda w: (w.iloc[-1] > w.iloc[:-1]).mean() if len(w) > 1 else np.nan, raw=False)
    return (r * 4).clip(0, 3.999)


def main():
    data = load_data()
    p = validated_params()
    cost = (5.5 + 5.0) / 1e4
    CORR_WIN = 168
    print(f"=== R11: Correlation-conditional leverage-UP (corr window={CORR_WIN}) ===\n")

    closes = pd.DataFrame({s: df["close"].astype(float) for s, df in data.items()})
    rets = closes.pct_change()
    corr = avg_pairwise_corr(rets, CORR_WIN)
    qr = expanding_quartile_rank(corr)   # causal 0..3; 0 = lowest-corr (best) regime

    pos_all, fwd_all, net_all = {}, {}, {}
    for s, df in data.items():
        sg = tsmom_signals(df, p)
        close = df["close"].astype(float)
        pos_all[s] = sg["position"]; fwd_all[s] = close.shift(-1) / close - 1.0
        turn = pos_all[s].diff().abs().fillna(pos_all[s].abs())
        net_all[s] = (pos_all[s] * fwd_all[s] - turn * cost).fillna(0.0)
    base = pd.DataFrame(net_all).mean(axis=1)
    cut = oos_cutoff(base.index)

    def book_with(mult_series):
        nets = {}
        for s in data:
            m = mult_series.reindex(pos_all[s].index).fillna(1.0)
            pos_ov = pos_all[s] * m
            turn = pos_ov.diff().abs().fillna(pos_ov.abs())
            nets[s] = (pos_ov * fwd_all[s] - turn * cost).fillna(0.0)
        return pd.DataFrame(nets).mean(axis=1)

    print(f"baseline  FULL {ann_sharpe(base[base!=0]):+.3f}  "
          f"IS {ann_sharpe(base[(base.index<cut)&(base!=0)]):+.3f}  "
          f"OOS {ann_sharpe(base[(base.index>=cut)&(base!=0)]):+.3f}")
    print()
    # apply boost only on rebalance grid (avoid churn); boost when qr==0 (lowest corr)
    grid = pd.Series((np.arange(len(corr)) % p.rebalance) == 0, index=corr.index)
    for boost in (1.25, 1.5, 2.0):
        mult = pd.Series(np.where(qr <= 0.999, boost, 1.0), index=corr.index)
        mult = mult.where(grid).ffill().fillna(1.0)
        ov = book_with(mult)
        o_full = ann_sharpe(ov[ov != 0])
        o_is = ann_sharpe(ov[(ov.index < cut) & (ov != 0)])
        o_oos = ann_sharpe(ov[(ov.index >= cut) & (ov != 0)])
        d = (ov - base)[base.index >= cut]; d = d[base[base.index >= cut] != 0]
        di = (ov - base)[base.index < cut]; di = di[base[base.index < cut] != 0]
        t = sig.mean_tstat(d); ti = sig.mean_tstat(di)
        print(f"boost {boost:>4}x in low-corr  FULL {o_full:+.3f}  IS {o_is:+.3f} (Δt {ti:+.2f})  "
              f"OOS {o_oos:+.3f} (Δt {t:+.2f} p {sig.normal_two_sided_p(t):.3f})")

    # also the symmetric continuous version: gross ~ (1 + a*(1 - qr/3)) capped
    print()
    for a in (0.5, 1.0):
        tilt = (1.0 + a * (1.0 - qr / 3.0)).clip(0.5, 2.0)
        tilt = tilt.where(grid).ffill().fillna(1.0)
        ov = book_with(tilt)
        o_oos = ann_sharpe(ov[(ov.index >= cut) & (ov != 0)])
        o_is = ann_sharpe(ov[(ov.index < cut) & (ov != 0)])
        d = (ov - base)[base.index >= cut]; d = d[base[base.index >= cut] != 0]
        print(f"continuous tilt a={a}  IS {o_is:+.3f}  OOS {o_oos:+.3f} "
              f"(Δt {sig.mean_tstat(d):+.2f} p {sig.normal_two_sided_p(sig.mean_tstat(d)):.3f})")


if __name__ == "__main__":
    main()
