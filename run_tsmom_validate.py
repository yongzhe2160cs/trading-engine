#!/usr/bin/env python3
"""
Rigorous walk-forward validation of the TSMOM survivor.

A single 70/30 split that shows ETH OOS Sharpe ~1.2 is thin evidence — it could
be one lucky cut. This applies the project's standard significance bar
(`analysis.edge_gate.verdict_from_sharpes`, |t| >= 2 across folds) to TSMOM:

  1. Split each symbol's history into N sequential folds (no per-fold tuning).
  2. Run the FIXED deployable config (lb=336, vol-target 20%) on each fold.
  3. Collect the per-fold annualised Sharpe and test whether the across-fold
     mean is distinguishable from zero.

PASS means the edge is statistically real across the whole history, not an
artefact of where the split landed. Folds with too few "in-market" bars are
dropped (a vol-targeted, near-always-in strategy rarely triggers this, but the
guard mirrors edge_gate's trade-count floor).

Run: python3 run_tsmom_validate.py --dir data/cache --folds 6
Exit code 0 if ETH passes (CI-friendly), 1 otherwise.
"""

from __future__ import annotations
import argparse
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from config.settings import SYMBOLS, TIMEFRAME, TAKER_FEE_BPS, SLIPPAGE_BPS
from data.csv_loader import load_multiple_csv
from strategy.tsmom import TsmomParams, backtest_tsmom
from analysis.edge_gate import verdict_from_sharpes

# Minimum in-market bars for a fold to count (mirrors edge_gate's noise floor,
# scaled up because TSMOM is near-always-in: a fold below this is too short).
MIN_BARS_PER_FOLD = 200

# The deployable configs the single-split screen pointed to.
CONFIGS = {
    "lb=336 vw=336": TsmomParams(lookback=336, vol_window=336),
    "lb=720 vw=336": TsmomParams(lookback=720, vol_window=336),
}


def fold_sharpes(df, params, folds, fee_bps, slippage_bps, funding_bps=0.0):
    """Per-fold annualised Sharpe for folds with enough in-market bars."""
    n = len(df)
    bounds = [int(n * k / folds) for k in range(folds + 1)]
    out = []
    for i in range(folds):
        sl = df.iloc[bounds[i] : bounds[i + 1]]
        m = backtest_tsmom(
            sl, params, fee_bps=fee_bps, slippage_bps=slippage_bps, funding_bps=funding_bps
        )
        if m["bars_in_market"] < MIN_BARS_PER_FOLD:
            continue
        out.append((m["sharpe"], m["total_return"], sl.index[0].date(), sl.index[-1].date()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/cache")
    ap.add_argument("--symbols", nargs="+", default=SYMBOLS)
    ap.add_argument("--timeframe", default=TIMEFRAME)
    ap.add_argument("--folds", type=int, default=6)
    ap.add_argument("--fee_bps", type=float, default=TAKER_FEE_BPS)
    ap.add_argument("--slippage_bps", type=float, default=float(SLIPPAGE_BPS))
    ap.add_argument(
        "--funding_bps",
        type=float,
        default=0.0,
        help="per-8h funding drag on |position| (0 to disable)",
    )
    ap.add_argument(
        "--rebalance",
        type=int,
        default=1,
        help="bars between position updates (24 = daily on 1h data)",
    )
    args = ap.parse_args()

    data = load_multiple_csv(args.dir, args.symbols, args.timeframe)
    if not data:
        print("No data loaded.")
        return 1

    configs = {name: replace(p, rebalance=args.rebalance) for name, p in CONFIGS.items()}
    print(
        f"\nTSMOM WALK-FORWARD VALIDATION (rolling {args.folds}-fold, fixed config, "
        f"|t|>=2 to PASS)\n  funding={args.funding_bps}bps/8h  "
        f"rebalance={args.rebalance} bars\n" + "=" * 88
    )
    eth_passed = False
    for cfg_name, params in configs.items():
        print(f"\nconfig {cfg_name}")
        print("-" * 88)
        for sym, df in data.items():
            folds = fold_sharpes(
                df, params, args.folds, args.fee_bps, args.slippage_bps, args.funding_bps
            )
            sharpes = [f[0] for f in folds]
            v = verdict_from_sharpes(sharpes, sym)
            if folds:
                detail = "  ".join(
                    f"{d0}->{d1}:{sh:+.2f}({r*100:+.0f}%)" for sh, r, d0, d1 in folds
                )
            else:
                detail = "(no qualifying folds)"
            mean = v.get("mean")
            tag = (
                f"mean={mean:+} t={v['t']} pos={v.get('positive')}/{v['n_folds']}"
                if mean is not None
                else v.get("reason", "")
            )
            print(f"  {sym:<16} {v['verdict']:<13} {tag}")
            print(f"      folds: {detail}")
            if sym.startswith("ETH") and v["verdict"] == "PASS":
                eth_passed = True

    print("\n" + "=" * 88)
    print(
        "RESULT:",
        (
            "ETH TSMOM edge is statistically significant — validated"
            if eth_passed
            else "ETH TSMOM did NOT pass the significance bar — treat as unproven"
        ),
    )
    return 0 if eth_passed else 1


if __name__ == "__main__":
    sys.exit(main())
