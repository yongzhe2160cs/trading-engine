"""R12: Funding-carry as an orthogonal sleeve / TSMOM diversifier.

Funding is mean-positive (~12%/yr, longs pay shorts). Two questions, both with a
6-month OOS holdout:
 (A) Sentiment: does funding predict forward price returns at 8h (HAC)? (memory
     says refuted — re-confirm on current data.)
 (B) Diversification: build a delta-neutral-ISH funding-carry sleeve and a
     directional one, measure standalone Sharpe AND correlation to the TSMOM
     book, then test whether a small carry allocation improves the COMBINED book
     Sharpe OOS (the genuinely-untested angle).

Run: .venv/bin/python3 analysis/research/research_funding_carry.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _harness import load_data, validated_params, ann_sharpe, oos_cutoff, sig, ROOT
from strategy.tsmom import tsmom_net_returns

FUND = {"BTC/USDT:USDT": "BTC_USDT_funding_full.csv",
        "ETH/USDT:USDT": "ETH_USDT_funding_full.csv",
        "SOL/USDT:USDT": "SOL_USDT_funding_full.csv"}


def load_funding(sym):
    f = pd.read_csv(ROOT / "data" / "cache" / FUND[sym])
    f["ts"] = pd.to_datetime(f["timestamp"], unit="ms", utc=True)
    return f.set_index("ts")["funding_rate"].sort_index()


def main():
    data = load_data()
    p = validated_params()
    cost = (5.5 + 5.0) / 1e4
    print("=== R12: Funding-carry sleeve / diversifier ===\n")

    # (A) funding -> forward 8h price return, pooled HAC
    print("(A) Does funding predict forward 8h return? (HAC, pooled)")
    xs, ys = [], []
    carry_rets = {}
    for s, df in data.items():
        close = df["close"].astype(float)
        fund = load_funding(s).reindex(close.index, method="ffill")
        # 8h forward return
        fwd8 = close.shift(-8) / close - 1.0
        # sample only at settlement bars (00,08,16 UTC)
        settle = close.index.hour.isin([0, 8, 16])
        d = pd.DataFrame({"f": fund, "r": fwd8})[settle].dropna()
        xs.append(d["f"].values); ys.append(d["r"].values)
        # (B) directional carry sleeve: short when funding>0 (collect), long when <0
        # earns funding on |pos| each settle + price PnL of pos over next 8h
        pos = -np.sign(fund).where(pd.Series(settle, index=close.index)).ffill().fillna(0.0)
        fwd1 = close.shift(-1) / close - 1.0
        # funding credited each settlement bar to the (short) position: -pos*funding
        # (short pays nothing/collects when funding>0): carry = -pos*fund at settle
        carry_income = (-pos * fund).where(pd.Series(settle, index=close.index), 0.0)
        turn = pos.diff().abs().fillna(pos.abs())
        carry_rets[s] = (pos * fwd1 + carry_income - turn * cost).fillna(0.0)
    x = np.concatenate(xs); y = np.concatenate(ys)
    rr = sig.newey_west_se_slope(x, y)
    print(f"   beta={rr['slope']:.3f} HAC_t={rr['t']:.2f} p={sig.normal_two_sided_p(rr['t']):.3f} "
          f"(n={len(x)})\n")

    # (B) carry sleeve standalone + correlation to TSMOM + combined book
    tsmom = pd.DataFrame({s: tsmom_net_returns(df, p) for s, df in data.items()}).mean(axis=1)
    carry = pd.DataFrame(carry_rets).mean(axis=1)
    common = tsmom.index.intersection(carry.index)
    tsmom, carry = tsmom.loc[common], carry.loc[common]
    cut = oos_cutoff(tsmom.index)
    corr = tsmom[tsmom != 0].corr(carry[tsmom != 0])
    print("(B) Directional funding-carry sleeve (short-when-funding-positive):")
    print(f"   standalone Sharpe FULL {ann_sharpe(carry[carry!=0]):+.3f}  "
          f"IS {ann_sharpe(carry[(carry.index<cut)&(carry!=0)]):+.3f}  "
          f"OOS {ann_sharpe(carry[(carry.index>=cut)&(carry!=0)]):+.3f}")
    print(f"   corr(carry, tsmom) = {corr:+.3f}")
    # combined book at several carry weights
    print("\n   combined TSMOM + w*carry book Sharpe:")
    for w in (0.0, 0.25, 0.5, 1.0):
        comb = tsmom + w * carry
        a = comb[comb != 0]
        isr = comb[(comb.index < cut) & (comb != 0)]; oosr = comb[(comb.index >= cut) & (comb != 0)]
        print(f"     w={w:<4} FULL {ann_sharpe(a):+.3f}  IS {ann_sharpe(isr):+.3f}  OOS {ann_sharpe(oosr):+.3f}")


if __name__ == "__main__":
    main()
