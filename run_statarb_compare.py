#!/usr/bin/env python3
"""
Real-data backtest of BTC-ETH Kalman statistical arbitrage on 1h closes.

Loads BTC and ETH 1h OHLCV from data/cache, aligns them on a common index, and
runs the dollar-neutral Kalman pair under a few fixed entry/exit z thresholds.
Chronological IS/OOS split (no per-fold tuning -> no overfitting). Reports net
Sharpe / return / drawdown / trade count per slice.

Because the book is market-neutral, the benchmark is *zero* (cash), not buy &
hold -- any positive risk-adjusted return is pure spread-reversion alpha.

Run: python3 run_statarb_compare.py --dir data/cache
"""

from __future__ import annotations
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from config.settings import to_cache_key
from data.csv_loader import load_ohlcv_csv
from strategy.stat_arb import StatArbParams, backtest_stat_arb

CONFIGS = {
    "z 2.0/0.5": StatArbParams(entry_z=2.0, exit_z=0.5),
    "z 2.5/0.5": StatArbParams(entry_z=2.5, exit_z=0.5),
    "z 1.5/0.25": StatArbParams(entry_z=1.5, exit_z=0.25),
    "z 2.0/0.0": StatArbParams(entry_z=2.0, exit_z=0.0),
}


def _fmt(m: dict) -> str:
    return (
        f"ret={m['total_return']*100:>7.1f}% sharpe={m['sharpe']:>6.2f} "
        f"maxDD={m['max_drawdown']*100:>6.1f}% calmar={m['calmar']:>5.2f} "
        f"expo={m['exposure']*100:>4.0f}% n={m['n_trades']:>4}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/cache")
    ap.add_argument("--timeframe", default="1h")
    ap.add_argument("--is_pct", type=float, default=0.70)
    ap.add_argument("--equity", type=float, default=10_000.0)
    args = ap.parse_args()

    d = Path(args.dir)
    btc = load_ohlcv_csv(d / f"{to_cache_key('BTC/USDT:USDT')}_{args.timeframe}.csv")["close"]
    eth = load_ohlcv_csv(d / f"{to_cache_key('ETH/USDT:USDT')}_{args.timeframe}.csv")["close"]
    common = btc.index.intersection(eth.index)
    btc, eth = btc.loc[common], eth.loc[common]

    split = int(len(common) * args.is_pct)
    btc_is, eth_is = btc.iloc[:split], eth.iloc[:split]
    btc_oos, eth_oos = btc.iloc[split:], eth.iloc[split:]

    print(
        f"\n{'='*100}\nBTC-ETH stat-arb | {common[0].date()}->{common[-1].date()} "
        f"({len(common)} aligned bars) | IS {len(btc_is)} / OOS {len(btc_oos)}\n"
        f"benchmark = 0 (market-neutral book)\n{'='*100}"
    )
    for name, p in CONFIGS.items():
        m_is = backtest_stat_arb(btc_is, eth_is, p, initial_equity=args.equity)
        m_oos = backtest_stat_arb(btc_oos, eth_oos, p, initial_equity=args.equity)
        print(f"  {name:<12}")
        print(f"      IS : {_fmt(m_is)}")
        print(f"      OOS: {_fmt(m_oos)}")


if __name__ == "__main__":
    main()
