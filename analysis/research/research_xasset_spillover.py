"""R2: Cross-asset momentum spillover — does BTC momentum lead ETH/SOL?

Crypto majors are ~0.8 contemporaneously correlated; the *tradable* question is
whether BTC's trailing return predicts ETH/SOL returns 1-4h LATER, beyond the
target's own momentum (else it's just shared beta). We run HAC lead-lag
regressions and a tradable lead signal with an OOS holdout.

Run: .venv/bin/python3 analysis/research/research_xasset_spillover.py
"""

from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _harness import load_data, ann_sharpe, oos_cutoff, sig


def trailing_ret(close: pd.Series, L: int) -> pd.Series:
    return close / close.shift(L) - 1.0


def main():
    data = load_data()
    close = {s: d["close"].astype(float) for s, d in data.items()}
    btc = close["BTC/USDT:USDT"]
    print("=== R2: BTC -> ETH/SOL momentum spillover ===\n")

    # Lead-lag HAC regression: target fwd-h return ~ BTC trailing-L return,
    # WITH the target's own trailing-L return as a control (isolate spillover).
    for tgt_name, key in [("ETH", "ETH/USDT:USDT"), ("SOL", "SOL/USDT:USDT")]:
        c = close[key]
        print(f"--- target {tgt_name} ---")
        print(
            f"{'BTC_lb':>7}{'lead_h':>7}{'beta_BTC':>10}{'HAC_t':>8}{'p':>8}"
            f"{'beta_own':>10}{'own_t':>8}"
        )
        for L in (1, 4, 24):
            bmom = trailing_ret(btc, L)
            omom = trailing_ret(c, L)
            for h in (1, 2, 3, 4):
                fwd = c.shift(-h) / c - 1.0
                d = pd.concat([fwd, bmom, omom], axis=1).dropna()
                d = d[np.isfinite(d).all(axis=1)]
                y = d.iloc[:, 0].values
                X = d.iloc[:, 1:].values
                # OLS with intercept, then HAC SE on BTC coeff via significance helper
                Xc = np.column_stack([np.ones(len(X)), X])
                beta, *_ = np.linalg.lstsq(Xc, y, rcond=None)
                resid = y - Xc @ beta
                # HAC slope SE: reuse newey_west_se_slope per-regressor (univariate)
                # approximate multi-reg HAC via partialled-out BTC momentum
                # residualise BTC mom on own mom + const
                bx = np.column_stack([np.ones(len(X)), X[:, 1]])
                bb, *_ = np.linalg.lstsq(bx, X[:, 0], rcond=None)
                btc_resid = X[:, 0] - bx @ bb
                rr = sig.newey_west_se_slope(btc_resid, y)
                tb = rr["t"]
                pb = sig.normal_two_sided_p(tb)
                print(
                    f"{L:>7}{h:>7}{beta[1]:>10.4f}{tb:>8.2f}{pb:>8.3f}" f"{beta[2]:>10.4f}{'':>8}"
                )
        print()

    # Tradable lead signal: long target when BTC trailing-L>0, short when <0,
    # held h bars; compare IS/OOS Sharpe. Control: does it beat own-momentum?
    print("--- tradable BTC-lead signal (L=24h, daily rebalance, net of 10.5bp) ---")
    cost = (5.5 + 5.0) / 1e4
    for tgt_name, key in [("ETH", "ETH/USDT:USDT"), ("SOL", "SOL/USDT:USDT")]:
        c = close[key]
        fwd = c.shift(-1) / c - 1.0
        for L in (24,):
            sigBTC = np.sign(trailing_ret(btc, L)).fillna(0.0)
            sigOWN = np.sign(trailing_ret(c, L)).fillna(0.0)
            grid = (np.arange(len(c)) % 24) == 0
            for nm, ssig in [("BTC-lead", sigBTC), ("own-mom", sigOWN)]:
                pos = ssig.where(pd.Series(grid, index=c.index)).ffill().fillna(0.0)
                turn = pos.diff().abs().fillna(pos.abs())
                net = (pos * fwd - turn * cost).fillna(0.0)
                cut = oos_cutoff(c.index)
                isr = net[(net.index < cut) & (net != 0)]
                oosr = net[(net.index >= cut) & (net != 0)]
                print(
                    f"{tgt_name} {nm:<9} IS Sharpe {ann_sharpe(isr):>6.3f}  "
                    f"OOS Sharpe {ann_sharpe(oosr):>6.3f}"
                )
        print()


if __name__ == "__main__":
    main()


def contrarian_test():
    """The HAC betas say BTC momentum predicts LOWER SOL fwd returns. Test the
    contrarian tradable form (short SOL when BTC recently up) with OOS holdout,
    and a per-year breakdown to see if the in-sample signal is regime-stable."""
    data = load_data()
    close = {s: d["close"].astype(float) for s, d in data.items()}
    btc = close["BTC/USDT:USDT"]
    cost = (5.5 + 5.0) / 1e4
    print("\n=== Contrarian BTC-lead (short target when BTC up), hourly rebalance ===")
    for tgt_name, key in [("SOL", "SOL/USDT:USDT"), ("ETH", "ETH/USDT:USDT")]:
        c = close[key]
        fwd = c.shift(-1) / c - 1.0
        for L in (4, 24):
            pos = -np.sign(trailing_ret(btc, L)).fillna(0.0)  # contrarian, hourly
            turn = pos.diff().abs().fillna(pos.abs())
            net = (pos * fwd - turn * cost).fillna(0.0)
            cut = oos_cutoff(c.index)
            isr = net[(net.index < cut) & (net != 0)]
            oosr = net[(net.index >= cut) & (net != 0)]
            # per-year
            yrs = {
                y: ann_sharpe(net[(net.index.year == y) & (net != 0)])
                for y in sorted(set(net.index.year))
            }
            ys = " ".join(f"{y}:{v:+.2f}" for y, v in yrs.items())
            print(
                f"{tgt_name} L={L:>2}  IS {ann_sharpe(isr):+.3f}  OOS {ann_sharpe(oosr):+.3f}  | {ys}"
            )
        # gross (no cost) to see if signal exists pre-cost at hourly churn
        pos = -np.sign(trailing_ret(btc, 24)).fillna(0.0)
        gross = (pos * fwd).fillna(0.0)
        g = gross[gross != 0]
        print(
            f"   {tgt_name} L=24 GROSS (no cost) Sharpe {ann_sharpe(g):+.3f}  "
            f"avg turnover {pos.diff().abs().mean():.3f}"
        )


if __name__ == "__main__":
    contrarian_test()
