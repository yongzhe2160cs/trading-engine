"""R25: Forward-vol targeting (DVOL implied vol blend).

Baseline TSMOM sizes positions by inverse *realized* vol (backward-looking).
DVOL (implied vol) is forward-looking — it reflects the options market's
expectation of future vol. When RV and IV diverge, IV may be a better vol
forecast. Hypothesis: blending IV into the vol estimate (weight = target_vol /
(α*IV + (1-α)*RV)) improves sizing quality → better risk-adjusted returns. BTC
& ETH only (DVOL available); SOL uses baseline RV. Net of cost, IS/OOS.

Run: .venv/bin/python3 analysis/research/research_forward_vol.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _harness import load_data, validated_params, ann_sharpe, oos_cutoff, sig, ROOT, BARS_PER_YEAR
from strategy.tsmom import tsmom_signals, tsmom_net_returns

DVOL = {"BTC/USDT:USDT": "BTC_dvol_1h.csv", "ETH/USDT:USDT": "ETH_dvol_1h.csv"}
COST = (5.5 + 5.0) / 1e4


def load_dvol(sym, index):
    d = pd.read_csv(ROOT / "data" / "cache" / DVOL[sym])
    d["ts"] = pd.to_datetime(d["timestamp"], unit="ms", utc=True)
    return (d.set_index("ts")["dvol_close"].sort_index() / 100.0).reindex(index, method="ffill")


def blended_book(data, p, alpha):
    """alpha = weight on IV in the vol blend (0=pure RV, 1=pure IV)."""
    nets = {}
    for s, df in data.items():
        close = df["close"].astype(float)
        sg = tsmom_signals(df, p)
        direction = sg["direction"]
        rv = sg["vol"]  # realized vol (already computed in tsmom_signals)
        if s in DVOL and alpha > 0:
            iv = load_dvol(s, close.index)
            blended = alpha * iv + (1.0 - alpha) * rv
        else:
            blended = rv
        weight = (p.target_vol / blended).clip(upper=p.max_leverage)
        weight = weight.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        grid = pd.Series((np.arange(len(close)) % p.rebalance) == 0, index=close.index)
        pos = (direction * weight).where(grid).ffill().fillna(0.0)
        warmup = max(p.lookback, p.vol_window)
        pos.iloc[:warmup] = 0.0
        fwd = close.shift(-1) / close - 1.0
        turn = pos.diff().abs().fillna(pos.abs())
        nets[s] = (pos * fwd - turn * COST).fillna(0.0)
    return pd.DataFrame(nets).mean(axis=1)


def main():
    data = load_data()
    p = validated_params()
    print("=== R25: Forward-vol targeting (DVOL IV blend) ===\n")
    print(f"note: IV blend applied to BTC & ETH only; SOL uses pure RV.\n")
    cut = None
    print(f"{'alpha(IV)':>10}{'FULL':>9}{'IS':>9}{'OOS':>9}{'OOS Δt':>9}")
    base_bk = None
    for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
        bk = blended_book(data, p, alpha)
        if cut is None:
            cut = oos_cutoff(bk.index)
            base_bk = bk.copy()
        a = bk[bk != 0]
        isr = bk[(bk.index < cut) & (bk != 0)]
        oosr = bk[(bk.index >= cut) & (bk != 0)]
        if alpha == 0.0:
            dt = 0.0
        else:
            d = (bk - base_bk)[bk.index >= cut]
            d = d[base_bk[base_bk.index >= cut] != 0]
            dt = sig.mean_tstat(d)
        print(f"{alpha:>10.2f}{ann_sharpe(a):>9.3f}{ann_sharpe(isr):>9.3f}"
              f"{ann_sharpe(oosr):>9.3f}{dt:>9.2f}")


if __name__ == "__main__":
    main()
