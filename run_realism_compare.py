#!/usr/bin/env python3
"""
Execution-realism comparison on real BTC/ETH/SOL data.

Runs the SHIPPED default strategy twice per symbol — once with idealised fills
(legacy) and once with the full execution-realism layer enabled (market impact,
partial fills, overnight-gap fills, and leveraged liquidation) — and prints the
side-by-side cost of realism. Then bootstraps the realism-on trade returns
1000× to put confidence intervals around Sharpe and max drawdown, and writes an
HTML report (with the Monte-Carlo section) per symbol.

Run:
    python run_realism_compare.py --dir data/cache
    python run_realism_compare.py --capital 1000000 --leverage 10
"""

from __future__ import annotations
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from config.settings import STRATEGY, RISK, SYMBOLS, TIMEFRAME, RESULTS_DIR
from data.csv_loader import load_multiple_csv
from backtest.engine import run_backtest, RealismParams
from analysis.montecarlo import bootstrap, format_report
from analysis.report import save_report


def _summary(result) -> str:
    m = result.metrics()
    if "error" in m:
        return f"  {'ERR: ' + m['error']}"
    gaps = sum(t.gap_risk for t in result.trades)
    liqs = sum(t.liquidated for t in result.trades)
    impact = sum(t.impact_cost for t in result.trades)
    multibar = sum(t.fill_bars > 1 for t in result.trades)
    return (
        f"  ret={m['total_return']:>9}  sharpeD={m['sharpe_daily']:>6}  "
        f"maxDD={m['max_drawdown']:>8}  n={m['n_trades']:>4}  "
        f"gap={gaps:>3}  liq={liqs:>3}  multibar_fills={multibar:>3}  "
        f"impact=${impact:,.0f}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/cache")
    ap.add_argument("--symbols", nargs="+", default=SYMBOLS)
    ap.add_argument("--timeframe", default=TIMEFRAME)
    ap.add_argument(
        "--capital",
        type=float,
        default=10_000.0,
        help="initial equity (large books surface impact/partial fills)",
    )
    ap.add_argument(
        "--leverage",
        type=float,
        default=1.0,
        help="leverage for the liquidation model (1.0 ≈ never liquidates)",
    )
    ap.add_argument("--n-sims", type=int, default=1000)
    ap.add_argument("--no-report", action="store_true")
    args = ap.parse_args()

    realism = RealismParams(
        market_impact=True,
        impact_coef=0.1,
        impact_exponent=0.5,
        partial_fills=True,
        max_vol_fraction=0.10,
        max_fill_bars=5,
        gap_detection=True,
        gap_threshold=0.02,
        liquidation=True,
        leverage=args.leverage,
        maint_margin_rate=0.005,
    )

    data = load_multiple_csv(args.dir, args.symbols, args.timeframe)
    if not data:
        print("No data loaded — check --dir / --symbols / --timeframe.")
        return

    print(
        f"\nExecution-realism comparison | capital=${args.capital:,.0f} "
        f"leverage={args.leverage}x | {args.n_sims} MC sims\n"
    )

    for sym, df in data.items():
        print("=" * 110)
        print(f"{sym}  | {df.index[0].date()} → {df.index[-1].date()}  ({len(df)} bars)")
        print("=" * 110)

        r_base = run_backtest(
            df, sym, params=STRATEGY, risk_params=RISK, initial_equity=args.capital
        )
        r_real = run_backtest(
            df, sym, params=STRATEGY, risk_params=RISK, initial_equity=args.capital, realism=realism
        )
        print("  idealised fills (legacy):")
        print(_summary(r_base))
        print("  realism on (impact + partial fills + gaps + liquidation):")
        print(_summary(r_real))

        # Monte-Carlo on the realistic trade returns
        mc = bootstrap(
            r_real, n_sims=args.n_sims, seed=1, initial_equity=args.capital, return_samples=True
        )
        if "error" not in mc:
            print()
            print("\n".join("  " + ln for ln in format_report(mc).splitlines()))

        if not args.no_report:
            safe = sym.replace("/", "_").replace(":", "_")
            path = RESULTS_DIR / f"{safe}_realism_report.html"
            save_report(r_real, df_ohlcv=df, path=path, mc_stats=mc if "error" not in mc else None)
            print(f"\n  HTML report → {path}")
        print()


if __name__ == "__main__":
    main()
