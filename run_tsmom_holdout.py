#!/usr/bin/env python3
"""
TSMOM recent-holdout test — "if you had deployed the locked config a year ago,
what actually happened?"

Every other TSMOM validation (folds, return-level significance) uses the full
5.4y history. This is the most conservative, intuitive check: lock the deployable
config (lb=720, vol-target 20%, leverage cap 1.0, daily rebalance) and report the
3-major book's performance over just the most recent N months — a pseudo-live
window — against an equal-weight buy & hold of the same majors. No fitting
happens in the window; the lookback/vol estimates simply roll through it.

Run: python3 run_tsmom_holdout.py --dir data/cache
"""

from __future__ import annotations
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd

from config.settings import TIMEFRAME, TAKER_FEE_BPS, SLIPPAGE_BPS, FUNDING_BPS, TSMOM_DEPLOY_PARAMS
from data.csv_loader import load_multiple_csv
from strategy.tsmom import TsmomParams, tsmom_net_returns
from analysis.significance import annualised_sharpe

MAJORS = ["BTC_USDT_USDT", "ETH_USDT_USDT", "SOL_USDT_USDT"]
# Sourced from config.settings so holdout always reflects the live parameters.
DEPLOY = TsmomParams(**TSMOM_DEPLOY_PARAMS)


def _book_and_bh(data, fee_bps, slippage_bps, funding_bps):
    nets = {
        s: tsmom_net_returns(df, DEPLOY, fee_bps, slippage_bps, funding_bps)
        for s, df in data.items()
    }
    book = pd.DataFrame(nets).dropna(how="any").mean(axis=1)
    closes = pd.DataFrame({s: df["close"].astype(float) for s, df in data.items()})
    closes = closes.reindex(book.index)
    bh = closes.pct_change().mean(axis=1)  # equal-weight basket return
    return book, bh


def _window_stats(series, start):
    w = series[series.index >= start]
    eq = (1.0 + w).cumprod()
    dd = float(((eq - eq.cummax()) / eq.cummax()).min()) if len(eq) else 0.0
    return float(eq.iloc[-1] - 1.0) if len(eq) else 0.0, dd, w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/cache")
    ap.add_argument("--symbols", nargs="+", default=MAJORS)
    ap.add_argument("--timeframe", default=TIMEFRAME)
    ap.add_argument("--months", nargs="+", type=int, default=[12, 6, 3])
    ap.add_argument("--fee_bps", type=float, default=TAKER_FEE_BPS)
    ap.add_argument("--slippage_bps", type=float, default=float(SLIPPAGE_BPS))
    ap.add_argument("--funding_bps", type=float, default=float(FUNDING_BPS))
    args = ap.parse_args()

    data = load_multiple_csv(args.dir, args.symbols, args.timeframe)
    if len(data) < 2:
        print("Need the majors in data/cache.")
        return 1

    book, bh = _book_and_bh(data, args.fee_bps, args.slippage_bps, args.funding_bps)
    idx = book.index

    print(
        f"\nTSMOM RECENT HOLDOUT — deployable config (lb={DEPLOY.lookback}, daily "
        f"rebalance, lev cap {DEPLOY.max_leverage}, funding {args.funding_bps} bp/8h)\n" + "=" * 92
    )
    print(
        f"  {'window':<10} {'dates':<26} {'TSMOM ret':>10} {'Sharpe':>7} "
        f"{'maxDD':>7} {'B&H ret':>9} {'edge':>8}"
    )
    for m in sorted(args.months, reverse=True):
        start = idx[-1] - pd.Timedelta(days=int(m * 30.44))
        t_ret, t_dd, w = _window_stats(book, start)
        bh_ret, _, _ = _window_stats(bh.fillna(0.0), start)
        sh = annualised_sharpe(w[w != 0].to_numpy(), 24 * 365)
        dates = f"{w.index[0].date()}->{w.index[-1].date()}"
        print(
            f"  last {m:>2}mo  {dates:<26} {t_ret*100:>+9.1f}% {sh:>+7.2f} "
            f"{t_dd*100:>+6.1f}% {bh_ret*100:>+8.1f}% {(t_ret-bh_ret)*100:>+7.1f}%"
        )

    print("=" * 92)
    print(
        "'edge' = TSMOM minus buy & hold over the window. The strategy's purpose is\n"
        "downside protection via trend timing — judge it on the edge column through a\n"
        "drawdown, not on absolute return through a sharp reversal (momentum lags turns)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
