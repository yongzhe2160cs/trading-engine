#!/usr/bin/env python3
"""
Honest real-data backtest of Time-Series Momentum (TSMOM) on BTC/ETH/SOL 1h.

Chronological IS/OOS split (no grid search → no overfitting). For each symbol we
sweep a few fixed lookback windows and report net-of-cost Sharpe / return / DD on
in-sample and out-of-sample slices side by side, so we see what GENERALISES.

A buy-and-hold benchmark is printed per slice as the bar TSMOM must clear.

Run: python run_tsmom_compare.py --dir data/cache
"""

from __future__ import annotations
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from config.settings import SYMBOLS, TIMEFRAME, TAKER_FEE_BPS, SLIPPAGE_BPS
from data.csv_loader import load_multiple_csv
from strategy.tsmom import TsmomParams, backtest_tsmom

# Fixed configs — lookback/vol_window in bars (1h). 24h, 7d, 14d, 30d.
CONFIGS = {
    "lb=24  vw=72": TsmomParams(lookback=24, vol_window=72),
    "lb=168 vw=168": TsmomParams(lookback=168, vol_window=168),
    "lb=336 vw=336": TsmomParams(lookback=336, vol_window=336),
    "lb=720 vw=336": TsmomParams(lookback=720, vol_window=336),
}


def _bh(df) -> dict:
    """Buy-and-hold benchmark over the slice."""
    r = float(df["close"].iloc[-1] / df["close"].iloc[0] - 1.0)
    return {"total_return": r}


def _fmt(m: dict) -> str:
    return (
        f"ret={m['total_return']*100:>7.1f}% sharpe={m['sharpe']:>5.2f} "
        f"maxDD={m['max_drawdown']*100:>6.1f}% calmar={m['calmar']:>5.2f} "
        f"expo={m['exposure']*100:>4.0f}% turn={m['avg_turnover']:.3f}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/cache")
    ap.add_argument("--symbols", nargs="+", default=SYMBOLS)
    ap.add_argument("--timeframe", default=TIMEFRAME)
    ap.add_argument("--is_pct", type=float, default=0.70)
    ap.add_argument("--equity", type=float, default=10_000.0)
    ap.add_argument("--fee_bps", type=float, default=TAKER_FEE_BPS)
    ap.add_argument("--slippage_bps", type=float, default=float(SLIPPAGE_BPS))
    args = ap.parse_args()

    data = load_multiple_csv(args.dir, args.symbols, args.timeframe)
    if not data:
        print("No data loaded.")
        return

    for sym, df in data.items():
        split = int(len(df) * args.is_pct)
        df_is, df_oos = df.iloc[:split], df.iloc[split:]
        print(
            f"\n{'='*104}\n{sym}  | IS {df_is.index[0].date()}→{df_is.index[-1].date()} "
            f"({len(df_is)})  | OOS {df_oos.index[0].date()}→{df_oos.index[-1].date()} ({len(df_oos)})\n{'='*104}"
        )
        print(
            f"  {'buy & hold':<16}  IS ret={_bh(df_is)['total_return']*100:>7.1f}%   "
            f"OOS ret={_bh(df_oos)['total_return']*100:>7.1f}%"
        )
        for name, p in CONFIGS.items():
            m_is = backtest_tsmom(
                df_is,
                p,
                fee_bps=args.fee_bps,
                slippage_bps=args.slippage_bps,
                initial_equity=args.equity,
            )
            m_oos = backtest_tsmom(
                df_oos,
                p,
                fee_bps=args.fee_bps,
                slippage_bps=args.slippage_bps,
                initial_equity=args.equity,
            )
            print(f"  {name:<16}")
            print(f"      IS : {_fmt(m_is)}")
            print(f"      OOS: {_fmt(m_oos)}")


if __name__ == "__main__":
    main()
