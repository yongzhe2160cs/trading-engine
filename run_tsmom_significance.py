#!/usr/bin/env python3
"""
Return-level significance of the TSMOM survivor — the higher-power complement
to the across-fold Sharpe t-ratio.

`run_tsmom_validate.py` / `edge_gate` judge TSMOM by the across-fold Sharpe
t-ratio (n = #folds), which is conservative and low-power: it can call a
genuinely significant return series "borderline" purely on fold-to-fold Sharpe
variance. This runner instead tests the **daily return series** of the strategy
directly with `analysis.significance`:

  * Newey-West (HAC) t-stat on the mean daily return (autocorrelation-robust),
  * annualised Sharpe, and
  * a stationary-bootstrap 95% CI on the Sharpe + P(Sharpe <= 0).

It reports the 3-major (BTC/ETH/SOL) equal-weight book — the best packaging from
`TSMOM_UNIVERSE_FINDINGS.md` — plus each major individually, for the deployable
long lookbacks. Hourly net returns are compounded to daily before testing.

Run: python3 run_tsmom_significance.py --dir data/cache --n-boot 5000
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd

from config.settings import TIMEFRAME, TAKER_FEE_BPS, SLIPPAGE_BPS, FUNDING_BPS
from data.csv_loader import load_multiple_csv
from strategy.tsmom import TsmomParams, tsmom_net_returns
from analysis.significance import bootstrap_count_arg, significance_report, format_report

MAJORS = ["BTC_USDT_USDT", "ETH_USDT_USDT", "SOL_USDT_USDT"]
PERIODS_PER_YEAR = 365  # daily returns


def build_configs(rebalance: int) -> dict:
    return {
        "lb=720 vw=336": TsmomParams(lookback=720, vol_window=336, rebalance=rebalance),
        "lb=336 vw=336": TsmomParams(lookback=336, vol_window=336, rebalance=rebalance),
    }


def to_daily(net_hourly: pd.Series) -> pd.Series:
    """Compound an hourly net-return series into daily net returns."""
    return net_hourly.resample("1D").apply(lambda r: (1.0 + r).prod() - 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/cache")
    ap.add_argument("--symbols", nargs="+", default=MAJORS)
    ap.add_argument("--timeframe", default=TIMEFRAME)
    ap.add_argument("--fee_bps", type=float, default=TAKER_FEE_BPS)
    ap.add_argument("--slippage_bps", type=float, default=float(SLIPPAGE_BPS))
    ap.add_argument("--funding_bps", type=float, default=float(FUNDING_BPS),
                    help="per-8h funding drag on |position| (0 to disable)")
    ap.add_argument("--rebalance", type=int, default=24,
                    help="bars between position updates (24 = daily on 1h data)")
    ap.add_argument("--n-boot", type=bootstrap_count_arg, default=5000)
    args = ap.parse_args()
    configs = build_configs(args.rebalance)

    data = load_multiple_csv(args.dir, args.symbols, args.timeframe)
    if not data:
        print("No data loaded.")
        return 1

    print(f"\nTSMOM RETURN-LEVEL SIGNIFICANCE (daily returns, HAC t-stat + "
          f"stationary bootstrap, {args.n_boot} resamples)\n" + "=" * 120)
    print(f"costs: {args.fee_bps}+{args.slippage_bps} bps/turnover, "
          f"funding {args.funding_bps} bps/8h on |position|, "
          f"rebalance every {args.rebalance} bars")
    print("PASS = HAC two-sided p < 0.05 AND bootstrap 95% Sharpe CI excludes 0.\n")

    for cfg_name, p in configs.items():
        print(f"config {cfg_name}")
        print("-" * 120)
        # per-asset
        daily_by_sym = {}
        for sym, df in data.items():
            net = tsmom_net_returns(df, p, args.fee_bps, args.slippage_bps,
                                    args.funding_bps)
            daily = to_daily(net)
            daily_by_sym[sym] = daily
            rep = significance_report(daily.to_numpy(), PERIODS_PER_YEAR,
                                      label=sym, n_boot=args.n_boot, seed=0)
            print("  " + format_report(rep))

        # equal-weight majors book: average the per-asset daily returns on the
        # common calendar (each leg already vol-targeted).
        book = pd.DataFrame(daily_by_sym).dropna(how="any").mean(axis=1)
        rep = significance_report(book.to_numpy(), PERIODS_PER_YEAR,
                                  label="MAJORS (equal wt)", n_boot=args.n_boot, seed=0)
        print("  " + format_report(rep))
        print()

    print("=" * 120)
    print("Read alongside run_tsmom_validate.py: the fold t-ratio is a conservative\n"
          "robustness check; this is the powerful return-level test. A strategy that\n"
          "passes here but is fold-count-sensitive there is real-but-regime-variable,\n"
          "not noise — which is exactly the TSMOM picture.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
