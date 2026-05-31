"""R17: Lookback-ensemble robustness vs the single lb=720 config.

The deployed book uses a single lookback=720. The overfitting audit (PR #162)
found no config clears DSR>0.95 and recommended sizing below backtest Sharpe.
A standard MOP-2012 robustness device is to BLEND several lookbacks (direction =
mean sign across horizons) so the single-lookback choice is no longer an overfit
lever. Question: does a lookback ensemble match the single-720 Sharpe while being
MORE STABLE (per-year, OOS) — i.e. lower selection risk for deployment?

Compares single lb in {360,540,720,1080} and a blended ensemble
{360,540,720,1080}; reports FULL/IS/OOS Sharpe + per-year. Net of cost.

Run: .venv/bin/python3 analysis/research/research_lookback_ensemble.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _harness import load_data, validated_params, ann_sharpe, oos_cutoff, sig
from strategy.tsmom import TsmomParams, tsmom_net_returns


def book(data, params):
    return pd.DataFrame({s: tsmom_net_returns(df, params) for s, df in data.items()}).mean(axis=1)


def main():
    data = load_data()
    base = validated_params()
    print("=== R17: Lookback-ensemble robustness ===\n")
    configs = {
        "single lb=360": TsmomParams(lookback=360, vol_window=336, target_vol=0.20, max_leverage=1.0, rebalance=24, bars_per_year=base.bars_per_year),
        "single lb=540": TsmomParams(lookback=540, vol_window=336, target_vol=0.20, max_leverage=1.0, rebalance=24, bars_per_year=base.bars_per_year),
        "single lb=720": base,
        "single lb=1080": TsmomParams(lookback=1080, vol_window=336, target_vol=0.20, max_leverage=1.0, rebalance=24, bars_per_year=base.bars_per_year),
        "blend[360,540,720,1080]": TsmomParams(lookbacks=(360,540,720,1080), vol_window=336, target_vol=0.20, max_leverage=1.0, rebalance=24, bars_per_year=base.bars_per_year),
    }
    yrs = None
    rows = {}
    print(f"{'config':<26}{'FULL':>8}{'IS':>8}{'OOS':>8}   per-year")
    for nm, p in configs.items():
        bk = book(data, p)
        cut = oos_cutoff(bk.index)
        a = bk[bk != 0]
        full = ann_sharpe(a); isr = ann_sharpe(bk[(bk.index < cut) & (bk != 0)])
        oosr = ann_sharpe(bk[(bk.index >= cut) & (bk != 0)])
        if yrs is None:
            yrs = sorted(set(bk.index.year))
        py = []
        for y in yrs:
            sub = bk[(bk.index.year == y) & (bk != 0)]
            py.append(ann_sharpe(sub) if len(sub) > 50 else float("nan"))
        rows[nm] = py
        pystr = " ".join(f"{v:+.1f}" for v in py)
        print(f"{nm:<26}{full:>8.3f}{isr:>8.3f}{oosr:>8.3f}   {pystr}")
    # stability: std of per-year Sharpe across single configs vs blend
    singles = np.array([rows[k] for k in rows if k.startswith("single")])
    blend = np.array(rows["blend[360,540,720,1080]"])
    print(f"\nper-year Sharpe std (lower=more stable):")
    for nm in rows:
        v = np.array(rows[nm]); print(f"   {nm:<26} std {np.nanstd(v):.3f}")
    print(f"\nyears: {yrs}")


if __name__ == "__main__":
    main()
