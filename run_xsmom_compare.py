#!/usr/bin/env python3
"""
Cross-Sectional Momentum (XSMOM) screen — is ranking-based momentum an edge?

XSMOM (`strategy/xsmom.py`, Jegadeesh-Titman) is the dollar-neutral complement to
TSMOM: rank the universe each day, long the top-N momentum names, short the
bottom-N. This screens it on the same 11-asset crypto universe and the same
significance machinery as the TSMOM study (daily rebalance, conservative funding,
Newey-West HAC t-stat + stationary-bootstrap Sharpe CI), in three forms:

  * dollar-neutral  — long top-N / short bottom-N (gross ~2x, net 0)
  * long-only       — long top-N, no shorts (gross ~1x, net long)
  * EW buy & hold   — equal-weight all assets (the beta baseline)

The long-only and B&H rows share crypto's secular bull beta, so the honest
question is whether momentum SELECTION adds significant risk-adjusted return
*beyond* simply being long the basket — and whether the neutral book's
selection alpha survives the toxic crypto short leg.

Run: python3 run_xsmom_compare.py --dir data/cache
"""

from __future__ import annotations
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd

from config.settings import TIMEFRAME, TAKER_FEE_BPS, SLIPPAGE_BPS, FUNDING_BPS
from data.csv_loader import load_multiple_csv
from strategy.xsmom import XsmomParams, backtest_xsmom
from analysis.significance import significance_report

UNIVERSE = [
    "BTC_USDT_USDT",
    "ETH_USDT_USDT",
    "SOL_USDT_USDT",
    "BNB_USDT_USDT",
    "XRP_USDT_USDT",
    "ADA_USDT_USDT",
    "DOGE_USDT_USDT",
    "LTC_USDT_USDT",
    "LINK_USDT_USDT",
    "DOT_USDT_USDT",
    "AVAX_USDT_USDT",
]
LOOKBACKS = [336, 720, 1440]


def to_daily(net: pd.Series) -> pd.Series:
    return net.resample("1D").apply(lambda r: (1.0 + r).prod() - 1.0)


def screen(label, daily, n_boot):
    rep = significance_report(daily.to_numpy(), 365, label=label, n_boot=n_boot, seed=0)
    sig = "SIG" if rep["significant_5pct"] else "   "
    print(
        f"  {label:<22} Sharpe={rep['sharpe_ann']:+.2f}  "
        f"HAC t={rep['nw_t']:+.2f} p={rep['nw_p']:.3f}  "
        f"boot CI=[{rep['boot_ci_low']:+.2f},{rep['boot_ci_high']:+.2f}]  "
        f"P(SR<=0)={rep['boot_p_sharpe_le_0']:.3f}  [{sig}]"
    )
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/cache")
    ap.add_argument("--symbols", nargs="+", default=UNIVERSE)
    ap.add_argument("--timeframe", default=TIMEFRAME)
    ap.add_argument("--rebalance", type=int, default=24)
    ap.add_argument("--fee_bps", type=float, default=TAKER_FEE_BPS)
    ap.add_argument("--slippage_bps", type=float, default=float(SLIPPAGE_BPS))
    ap.add_argument("--funding_bps", type=float, default=float(FUNDING_BPS))
    ap.add_argument("--n-boot", type=int, default=3000)
    args = ap.parse_args()

    data = load_multiple_csv(args.dir, args.symbols, args.timeframe)
    if len(data) < 4:
        print("Need the wider universe — download it first (see README).")
        return 1

    print(
        f"\nXSMOM SCREEN — {len(data)} assets, daily rebalance, funding "
        f"{args.funding_bps} bps/8h, {args.n_boot} bootstraps\n" + "=" * 104
    )

    for kind, n_short in (("dollar-neutral", None), ("long-only", 0)):
        print(f"\n{kind} (long top-N{'' if n_short == 0 else ' / short bottom-N'})")
        print("-" * 104)
        for lb in LOOKBACKS:
            for nl in (2, 3):
                p = XsmomParams(
                    lookback=lb,
                    n_long=nl,
                    n_short=(nl if n_short is None else 0),
                    rebalance=args.rebalance,
                )
                m = backtest_xsmom(data, p, args.fee_bps, args.slippage_bps, args.funding_bps)
                daily = to_daily(m["net_returns"])
                tag = f"lb={lb} {nl}L/{nl}S" if n_short is None else f"lb={lb} top{nl}"
                rep = screen(tag, daily, args.n_boot)
                print(
                    f"      full-period: ret={m['total_return']*100:+.0f}%  "
                    f"maxDD={m['max_drawdown']*100:.0f}%  "
                    f"turnover/bar={m['avg_turnover']:.3f}"
                )

    # Beta baseline: equal-weight buy & hold of the whole basket.
    print("\nbeta baseline")
    print("-" * 104)
    closes = pd.DataFrame({s: df["close"].astype(float) for s, df in data.items()}).dropna(
        how="any"
    )
    bh = closes.pct_change().mean(axis=1)
    screen("EW buy & hold", to_daily(bh.fillna(0.0)), args.n_boot)

    print("\n" + "=" * 104)
    print(
        "Read: if long-only XSMOM is not clearly stronger than EW buy & hold, its\n"
        "'significance' is just long-crypto beta, not a selection edge — and the\n"
        "dollar-neutral book is the real test of momentum SELECTION alpha."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
