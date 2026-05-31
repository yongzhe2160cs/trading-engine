#!/usr/bin/env python3
"""
Backtest on real historical data from CSV/Parquet files — no API key / ccxt.

Drop OHLCV files anywhere and point this at them. Files may be named freely
(pass each with --files) or follow the cache convention
``{SYMBOL}_{timeframe}.csv`` in a directory (pass --dir).

Examples:
  python run_backtest_csv.py --files data/BTCUSDT_1h.csv
  python run_backtest_csv.py --dir data/cache --symbols BTC/USDT:USDT ETH/USDT:USDT
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from config.settings import STRATEGY, RISK, SYMBOLS, TIMEFRAME, RESULTS_DIR
from config.validate import print_validation_report
from data.csv_loader import load_ohlcv_csv, load_multiple_csv
from backtest.engine import run_backtest
from utils.logger import get_logger

log = get_logger("run_backtest_csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="+", help="explicit CSV/Parquet file paths")
    ap.add_argument("--dir", help="directory of {SYMBOL}_{tf} files")
    ap.add_argument("--symbols", nargs="+", default=SYMBOLS)
    ap.add_argument("--timeframe", default=TIMEFRAME)
    ap.add_argument("--equity", type=float, default=10_000.0)
    ap.add_argument("--report", action="store_true", help="write HTML report per symbol")
    ap.add_argument(
        "--export-trades",
        action="store_true",
        help="write per-symbol trade journal CSV to results/",
    )
    ap.add_argument(
        "--mc", type=int, default=0, help="Monte-Carlo bootstrap sims per symbol (0 = off)"
    )
    # Strategy overrides (default = shipped config)
    ap.add_argument(
        "--no-adx-filter",
        action="store_true",
        help="disable the ADX trend filter (more trades on low-ADX data)",
    )
    ap.add_argument(
        "--no-partial-tp",
        action="store_true",
        help="disable partial TP — matches the current LIVE trader's behaviour",
    )
    ap.add_argument(
        "--risk", type=float, default=None, help="override risk_per_trade (e.g. 0.005 for 0.5%%)"
    )
    ap.add_argument("--max-hold", type=int, default=None, help="override max_hold_bars time stop")
    args = ap.parse_args()

    if not args.files and not args.dir:
        ap.error("provide --files or --dir")

    # Apply strategy/risk overrides
    from dataclasses import replace

    strat, risk_p = STRATEGY, RISK
    overrides = {}
    if args.no_adx_filter:
        overrides["adx_filter"] = False
    if args.no_partial_tp:
        overrides["partial_tp_enable"] = False
    if args.max_hold is not None:
        overrides["max_hold_bars"] = args.max_hold
    if overrides:
        strat = replace(STRATEGY, **overrides)
    if args.risk is not None:
        risk_p = replace(RISK, risk_per_trade=args.risk)
    if overrides or args.risk is not None:
        log.info(
            f"Config overrides: {overrides}"
            + (f" risk_per_trade={args.risk}" if args.risk is not None else "")
        )

    # Validate config before touching data
    print_validation_report(strat, risk_p)

    # Build {label: df}
    data: dict = {}
    if args.files:
        for fp in args.files:
            data[Path(fp).stem] = load_ohlcv_csv(fp)
    if args.dir:
        data.update(load_multiple_csv(args.dir, args.symbols, args.timeframe))

    if not data:
        log.error("No data loaded — check paths/names.")
        return

    summary = []
    results = {}
    for label, df in data.items():
        log.info(
            f"\n{'─'*60}\nBacktesting {label} | {len(df)} candles "
            f"({df.index[0]} → {df.index[-1]})"
        )
        result = run_backtest(
            df, label, params=strat, risk_params=risk_p, initial_equity=args.equity
        )
        m = result.metrics()
        if "error" in m:
            log.warning(f"{label}: {m['error']}")
            continue
        for k, v in m.items():
            log.info(f"  {k:<16}: {v}")
        summary.append((label, m))
        results[label] = result

        if args.mc > 0:
            from analysis.montecarlo import bootstrap, format_report

            log.info("\n" + format_report(bootstrap(result, n_sims=args.mc, seed=1)))

        if args.export_trades:
            from analysis.export import save_trades_csv

            safe = label.replace("/", "_").replace(":", "_")
            tp = save_trades_csv(result, RESULTS_DIR / f"{safe}_trades.csv")
            log.info(f"  trades → {tp}")

        if args.report:
            try:
                from analysis.report import save_report

                path = save_report(result, df_ohlcv=df)
                log.info(f"  report → {path}")
            except Exception as e:  # plotly optional
                log.warning(f"  report skipped: {e}")

    if summary:
        log.info("\n" + "=" * 60 + "\nSUMMARY (net of fees + funding)\n" + "=" * 60)
        for label, m in summary:
            log.info(
                f"{label:24s} | ret={m['total_return']:>8} | "
                f"sharpeD={m['sharpe_daily']:>6} | maxDD={m['max_drawdown']:>8} | "
                f"trades={m['n_trades']:>4} | expo={m['exposure']:>6}"
            )

    # ── Portfolio aggregation (equal-capital sleeves) ──────────────────
    if len(results) > 1:
        from analysis.portfolio import portfolio_metrics, return_correlation

        pm = portfolio_metrics(results)
        log.info("\n" + "=" * 60 + "\nPORTFOLIO (equal-capital sleeves)\n" + "=" * 60)
        for k, v in pm.items():
            log.info(f"  {k:<16}: {v}")
        log.info("\n  Daily-return correlation:")
        log.info("\n" + return_correlation(results).round(2).to_string())


if __name__ == "__main__":
    main()
