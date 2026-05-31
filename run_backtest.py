#!/usr/bin/env python3
"""
Run full backtest + walk-forward optimisation for all symbols.

Usage:
  python run_backtest.py [--symbols BTC/USDT:USDT ETH/USDT:USDT] [--no-wfo]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from config.profiles import PROFILE_NAMES
from config.settings import SYMBOLS, TIMEFRAME, LOOKBACK_DAYS, RESULTS_DIR, apply_profile
from data.fetcher import fetch_multiple
from backtest.engine import run_backtest
from backtest.optimizer import walk_forward
from analysis.report import save_report, print_summary
from utils.logger import get_logger

log = get_logger("run_backtest")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", nargs="+", default=SYMBOLS)
    ap.add_argument("--no-wfo", action="store_true", help="Skip walk-forward optimisation")
    ap.add_argument("--days", type=int, default=LOOKBACK_DAYS)
    ap.add_argument(
        "--profile",
        choices=list(PROFILE_NAMES),
        default=None,
        help="Apply a named config profile (conservative/aggressive/testnet) before backtesting",
    )
    args = ap.parse_args()

    profile = apply_profile(args.profile)
    if profile is not None:
        log.info(f"Profile: {profile.name} — {profile.description}")

    log.info(f"Fetching data for {args.symbols} ({args.days} days, {TIMEFRAME})")
    data = fetch_multiple(args.symbols, TIMEFRAME, args.days)

    all_metrics = {}

    for symbol, df in data.items():
        log.info(f"\n{'─'*60}")
        log.info(f"Backtesting {symbol} | {len(df)} candles")

        # ── 1. Full-history backtest with default params ─────────────
        result = run_backtest(df, symbol)
        result.print_metrics()
        print_summary(result)
        all_metrics[symbol] = result.metrics()

        # Save equity curve + HTML report
        eq_file = RESULTS_DIR / f"{symbol.replace('/', '_').replace(':','_')}_equity.csv"
        result.equity_curve.to_csv(eq_file)
        log.info(f"Equity curve saved → {eq_file}")

        report_path = save_report(result, df_ohlcv=df)
        log.info(f"HTML report saved  → {report_path}")

        # ── 2. Walk-forward optimisation ─────────────────────────────
        if not args.no_wfo:
            log.info(f"\nRunning walk-forward optimisation for {symbol}…")
            wfo_results = walk_forward(df, symbol, n_splits=5)
            oos_sharpes = [
                float(r["metrics"]["sharpe"]) for r in wfo_results if "sharpe" in r["metrics"]
            ]
            if oos_sharpes:
                log.info(f"WFO OOS Sharpe (mean): {sum(oos_sharpes)/len(oos_sharpes):.2f}")
                log.info(f"WFO OOS Sharpe (all):  {[round(s,2) for s in oos_sharpes]}")
            wfo_file = RESULTS_DIR / f"{symbol.replace('/', '_').replace(':','_')}_wfo.json"
            with open(wfo_file, "w") as f:
                json.dump(
                    [{"fold": r["fold"], "metrics": r["metrics"]} for r in wfo_results], f, indent=2
                )
            log.info(f"WFO results saved → {wfo_file}")

    # ── Summary ───────────────────────────────────────────────────────
    log.info("\n" + "=" * 60)
    log.info("SUMMARY")
    log.info("=" * 60)
    for sym, m in all_metrics.items():
        log.info(
            f"{sym:30s} | return={m['total_return']:>8} | sharpe={m['sharpe']:>6} | "
            f"maxDD={m['max_drawdown']:>8} | trades={m['n_trades']}"
        )


if __name__ == "__main__":
    main()
