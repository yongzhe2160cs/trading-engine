#!/usr/bin/env python3
"""
Per-year (regime) breakdown of a real-data backtest.

The 5.4y BTC/ETH/SOL sample spans the 2021 bull, the 2022 bear, the 2023
recovery and the 2024-25 bull. A single headline number hides the fact that a
trend-follower's edge is concentrated in trending regimes. This buckets closed
trades by calendar year and reports net PnL, win-rate and trade count — and the
buy&hold of each year for context — so we can see WHERE (and whether) the
strategy actually earns, and flag years with too few trades to be significant.

Run: python -m analysis.regime_breakdown --dir data/cache
"""

from __future__ import annotations
import argparse
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import STRATEGY, RISK, SYMBOLS, TIMEFRAME
from data.csv_loader import load_multiple_csv
from backtest.engine import run_backtest

MIN_TRADES_SIGNIFICANT = 10  # fewer than this in a bucket → not statistically meaningful


def _buyhold_pct(df, year) -> float:
    sl = df[df.index.year == year]
    if len(sl) < 2:
        return float("nan")
    return 100 * (sl["close"].iloc[-1] / sl["close"].iloc[0] - 1)


def breakdown(df, symbol):
    r = run_backtest(df, symbol, params=STRATEGY, risk_params=RISK, initial_equity=10_000)
    by_year = defaultdict(list)
    for t in r.trades:
        # exit_time is when PnL is realised; fall back to entry_time.
        ts = getattr(t, "exit_time", None) or getattr(t, "entry_time", None)
        if ts is not None:
            by_year[ts.year].append(t)
    rows = []
    for year in sorted(by_year):
        ts = by_year[year]
        net = sum(t.net_pnl for t in ts)
        wins = sum(1 for t in ts if t.net_pnl > 0)
        rows.append(
            {
                "year": year,
                "n": len(ts),
                "win%": round(100 * wins / len(ts), 1),
                "net_pnl": round(net, 1),
                "bh%": round(_buyhold_pct(df, year), 1),
                "sig": "" if len(ts) >= MIN_TRADES_SIGNIFICANT else "  (thin)",
            }
        )
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/cache")
    ap.add_argument("--symbols", nargs="+", default=SYMBOLS)
    ap.add_argument("--timeframe", default=TIMEFRAME)
    args = ap.parse_args()

    data = load_multiple_csv(args.dir, args.symbols, args.timeframe)
    for sym, df in data.items():
        print(
            f"\n{'='*70}\n{sym}  (long_only={STRATEGY.long_only}, adx_filter={STRATEGY.adx_filter})\n{'='*70}"
        )
        print(f"  {'year':<6}{'n':>5}{'win%':>8}{'net_pnl':>12}{'buy&hold%':>12}")
        for r in breakdown(df, sym):
            print(
                f"  {r['year']:<6}{r['n']:>5}{r['win%']:>8}{r['net_pnl']:>12}{r['bh%']:>12}{r['sig']}"
            )


if __name__ == "__main__":
    main()
