"""
run_execution_study.py — execution-cost optimisation report on real OHLCV.

Loads the cached 1h OHLCV for the configured symbols (data/cache/*.csv, produced
by data/download_binance.py) and prints the four execution studies from
analysis.execution_study, plus an optional JSON dump.

    python run_execution_study.py                       # BTC/ETH/SOL, TSMOM lb=720
    python run_execution_study.py --symbols SOL_USDT_USDT --lookback 720
    python run_execution_study.py --json results/execution_study.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from analysis.execution_study import run_full_study
from config.settings import DATA_DIR
from data.csv_loader import load_ohlcv_csv
from strategy.tsmom import TsmomParams


def _fmt_pct(x: float) -> str:
    return f"{x * 100:+.2f}%"


def _print_report(rep: dict) -> None:
    sym = rep["symbol"]
    print(f"\n{'=' * 64}")
    print(f"  EXECUTION STUDY — {sym}  ({rep['n_bars']} bars, TSMOM lb={rep['tsmom_lookback']})")
    print(f"{'=' * 64}")

    lm = rep["limit_vs_market"]
    print(f"\n[1] LIMIT (post-only) vs MARKET entry  @ {lm['maker_fill_prob']:.0%} fill")
    print(
        f"    cost/turnover : market {lm['market_cost_bps']:.2f}bps  "
        f"-> limit {lm['limit_expected_cost_bps']:.2f}bps  "
        f"(save {lm['per_turnover_saving_bps']:.2f}bps)"
    )
    print(f"    breakeven fill prob : {lm['breakeven_fill_prob']:.1%}  " f"(limit wins above this)")
    print(
        f"    total return  : market {_fmt_pct(lm['market']['total_return'])}  "
        f"-> limit {_fmt_pct(lm['limit']['total_return'])}  "
        f"(uplift {_fmt_pct(lm['return_uplift'])})"
    )
    print(
        f"    sharpe        : market {lm['market']['sharpe']:.2f}  "
        f"-> limit {lm['limit']['sharpe']:.2f}  (Δ{lm['sharpe_uplift']:+.2f})"
    )
    print("    fill-prob sweep (return uplift vs market):")
    for row in rep["fill_prob_sweep"]:
        print(
            f"        fill {row['fill_prob']:.0%}: "
            f"{_fmt_pct(row['return_uplift'])}  (cost {row['limit_cost_bps']:.2f}bps)"
        )

    et = rep["entry_timing"]
    print("\n[2] ENTRY TIMING (avg gap vs bar open)")
    for k in ("open", "close", "vwap"):
        print(
            f"    {k:5s}: mean {et[k]['mean_gap_vs_open_bps']:+.2f}bps  "
            f"abs {et[k]['mean_abs_gap_bps']:.1f}bps  "
            f"std {et[k]['std_gap_vs_open_bps']:.1f}bps"
        )
    print(f"    intrabar range: {et['intrabar_range_bps']:.0f}bps")

    tw = rep["twap_split"]
    print(
        f"\n[3] TWAP split  n={tw['n_children']}  "
        f"(order {tw['order_pct_of_daily_volume']:.0%} daily vol, "
        f"participation {tw['participation_oneshot']:.2%})"
    )
    print(
        f"    impact   : one-shot {tw['oneshot_impact_bps']:.3f}bps "
        f"-> TWAP {tw['twap_impact_bps']:.3f}bps  (save {tw['impact_saving_bps']:.3f}bps)"
    )
    print(
        f"    timing   : {tw['timing_risk_bps']:.2f}bps  (drift {tw['per_bar_drift_bps']:.0f}bps/bar)"
    )
    print(f"    NET save : {tw['net_saving_bps']:.3f}bps")

    print("\n[4] FEE TIERS by account size")
    for t in rep["fee_tiers"]["tiers"]:
        print(
            f"    ${t['account_size_usd']:>14,.0f}  {t['label']:<8} "
            f"taker {t['taker_bps']:.2f} maker {t['maker_bps']:+.2f}  "
            f"ret {_fmt_pct(t['total_return'])}  "
            f"cost-drag saved {_fmt_pct(t['cost_drag_saving_vs_retail'])}"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--symbols",
        nargs="+",
        default=["BTC_USDT_USDT", "ETH_USDT_USDT", "SOL_USDT_USDT"],
        help="cache file stems (without _<tf>.csv)",
    )
    ap.add_argument("--timeframe", default="1h")
    ap.add_argument(
        "--lookback",
        type=int,
        default=720,
        help="TSMOM lookback in bars (SOL lb=720 is the validated edge)",
    )
    ap.add_argument("--fill-prob", type=float, default=0.70)
    ap.add_argument("--json", default=None, help="optional path to dump full JSON")
    args = ap.parse_args()

    params = TsmomParams(lookback=args.lookback)
    reports = {}
    for stem in args.symbols:
        path = Path(DATA_DIR) / f"{stem}_{args.timeframe}.csv"
        if not path.exists():
            print(f"[skip] {path} not found")
            continue
        ohlcv = load_ohlcv_csv(path)
        rep = run_full_study(ohlcv, stem, params=params, maker_fill_prob=args.fill_prob)
        reports[stem] = rep
        _print_report(rep)

    if args.json and reports:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(reports, indent=2, default=float))
        print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
