#!/usr/bin/env python3
"""
Signal-funnel diagnostic: counts how many bars survive each entry filter, so we
can see WHICH condition is starving the strategy of trades on real data.

Run: python -m analysis.signal_funnel data/cache/BTC_USDT_USDT_1h.csv
"""

from __future__ import annotations
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import STRATEGY as P
from data.csv_loader import load_ohlcv_csv
from strategy.indicators import add_indicators


def funnel(df: pd.DataFrame, p=P) -> pd.DataFrame:
    df = add_indicators(df, p)

    cross_up = df["ema_cross_up"]
    cross_dn = df["ema_cross_down"]
    rsi_ob = getattr(p, "rsi_ob", 65)
    rsi_os = getattr(p, "rsi_os", 35)

    # Long-side conditions, evaluated independently and cumulatively.
    conds_long = {
        "ema_cross_up": cross_up,
        "trend_bull": df["trend_bull"],
        "rsi_band": (df["rsi"] >= 40) & (df["rsi"] <= rsi_ob),
        "vol_ratio>1": df["vol_ratio"] > 1.0,
        "adx>thr": (
            (df["adx"] > p.adx_threshold) if "adx" in df else pd.Series(True, index=df.index)
        ),
    }
    conds_short = {
        "ema_cross_down": cross_dn,
        "trend_bear": ~df["trend_bull"],
        "rsi_band": (df["rsi"] >= rsi_os) & (df["rsi"] <= 60),
        "vol_ratio>1": df["vol_ratio"] > 1.0,
        "adx>thr": (
            (df["adx"] > p.adx_threshold) if "adx" in df else pd.Series(True, index=df.index)
        ),
    }

    rows = []
    for side, conds, base in (("LONG", conds_long, cross_up), ("SHORT", conds_short, cross_dn)):
        cum = pd.Series(True, index=df.index)
        # marginal pass-rate per condition (independent) + cumulative survival
        for name, c in conds.items():
            indep = int(c.sum())
            cum = cum & c
            rows.append((side, name, indep, int(cum.sum())))
    out = pd.DataFrame(rows, columns=["side", "condition", "indep_pass", "cumulative"])
    return out, int(cross_up.sum()), int(cross_dn.sum())


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "data/cache/BTC_USDT_USDT_1h.csv"
    df = load_ohlcv_csv(path)
    table, n_up, n_dn = funnel(df)
    print(f"\n{path}  |  {len(df)} bars  |  ema_cross_up={n_up}  ema_cross_down={n_dn}\n")
    for side in ("LONG", "SHORT"):
        sub = table[table.side == side]
        print(f"── {side} funnel " + "─" * 40)
        for _, r in sub.iterrows():
            print(
                f"  {r['condition']:<16} indep={r['indep_pass']:>6}   cumulative={r['cumulative']:>5}"
            )
        print()


if __name__ == "__main__":
    main()
