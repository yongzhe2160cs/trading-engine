"""R10: Downside-vol (semivariance) targeting.

Baseline TSMOM sizes by *total* realised vol. A crash-prone asset and a
steadily-rising one with the same total vol get the same size, even though the
former carries more tail risk. Hypothesis: sizing by *downside* realised vol
(semi-deviation of negative bar returns) shrinks exposure ahead of crash-prone
regimes and improves Sortino / max-drawdown without sacrificing Sharpe.

Drop-in: replace the vol estimator in weight = target_vol/vol with a downside
semi-vol (annualised). Same sign, rebalance, cost. Compare Sharpe/Sortino/MaxDD
IS vs OOS.

Run: .venv/bin/python3 analysis/research/research_semivol.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _harness import load_data, validated_params, ann_sharpe, oos_cutoff, sig, BARS_PER_YEAR
from strategy.tsmom import tsmom_signals, realised_vol


def downside_vol(close: pd.Series, window: int, bpy: int) -> pd.Series:
    r = close.pct_change()
    neg = r.where(r < 0, 0.0)
    # semi-deviation: sqrt(mean of squared negative returns) * sqrt(bpy)
    semi = np.sqrt((neg ** 2).rolling(window).mean()) * np.sqrt(bpy)
    return semi.replace(0.0, np.nan)


def book(data, params, use_semivol):
    cost = (5.5 + 5.0) / 1e4
    nets = {}
    for s, df in data.items():
        close = df["close"].astype(float)
        sg = tsmom_signals(df, params)
        direction = sg["direction"]
        if use_semivol:
            dv = downside_vol(close, params.vol_window, params.bars_per_year)
            weight = (params.target_vol / dv).clip(upper=params.max_leverage)
            weight = weight.replace([np.inf, -np.inf], np.nan).fillna(0.0)
            grid = pd.Series((np.arange(len(close)) % params.rebalance) == 0, index=close.index)
            pos = (direction * weight).where(grid).ffill().fillna(0.0)
            warm = max(params.lookback, params.vol_window)
            pos.iloc[:warm] = 0.0
        else:
            pos = sg["position"]
        fwd = close.shift(-1) / close - 1.0
        turn = pos.diff().abs().fillna(pos.abs())
        nets[s] = (pos * fwd - turn * cost).fillna(0.0)
    return pd.DataFrame(nets).mean(axis=1)


def stats(ser):
    a = ser[ser != 0]
    sh = ann_sharpe(a)
    downside = a[a < 0].std(ddof=0)
    sortino = a.mean() / downside * np.sqrt(BARS_PER_YEAR) if downside > 0 else 0.0
    eq = (1 + ser).cumprod()
    dd = ((eq - eq.cummax()) / eq.cummax()).min()
    return sh, sortino, dd


def main():
    data = load_data()
    p = validated_params()
    print("=== R10: Downside-vol (semivariance) targeting ===\n")
    base = book(data, p, use_semivol=False)
    semi = book(data, p, use_semivol=True)
    cut = oos_cutoff(base.index)
    print(f"{'book':<14}{'win':<5}{'Sharpe':>9}{'Sortino':>9}{'MaxDD':>9}")
    for nm, ser in [("total-vol", base), ("semi-vol", semi)]:
        for wl, m in [("FULL", slice(None)), ("IS", ser.index < cut), ("OOS", ser.index >= cut)]:
            sub = ser.loc[m] if wl != "FULL" else ser
            sh, so, dd = stats(sub)
            print(f"{nm:<14}{wl:<5}{sh:>9.3f}{so:>9.3f}{dd:>9.2%}")
    d = (semi - base)[base.index >= cut]; d = d[base[base.index >= cut] != 0]
    t = sig.mean_tstat(d)
    print(f"\nOOS semi-minus-total HAC t={t:+.2f} p={sig.normal_two_sided_p(t):.3f}")
    di = (semi - base)[base.index < cut]; di = di[base[base.index < cut] != 0]
    print(f"IS  semi-minus-total HAC t={sig.mean_tstat(di):+.2f}")


if __name__ == "__main__":
    main()
