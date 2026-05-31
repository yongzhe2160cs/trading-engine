#!/usr/bin/env python3
"""
TSMOM live signal — today's target positions for the deployable book.

Prints the operational daily-rebalance decision for the 3-major TSMOM book at the
validated config (lb=720, vol-target 20%, leverage cap 2.0, rebalance daily). This
is the bridge from research to execution: a live loop fetches fresh bars, calls
`strategy.tsmom.latest_target_positions`, and trades each asset toward the printed
target weight (equal-capital split). On a non-rebalance bar the target equals the
held position, so re-running intraday will not flip-flop.

Sizing shown for a configurable account equity, with the implied notional per leg
(equity / n_assets * position). Compare against your *current* exchange position
to get the order to send. (This computes the target only — it does NOT place
orders; see LIVE_CHECKLIST before any live use.)

Run: python3 run_tsmom_signal.py --dir data/cache --equity 10000
"""
from __future__ import annotations
import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from config.settings import TIMEFRAME
from data.csv_loader import load_multiple_csv
from strategy.tsmom import TsmomParams, latest_target_positions

MAJORS = ["BTC_USDT_USDT", "ETH_USDT_USDT", "SOL_USDT_USDT"]
# Validated at lev cap 2.0; deploy at 1.0 — the cap barely binds (avg exposure
# ~0.32x) so 1.0 keeps the edge (Sharpe 1.14 vs 1.15) with no liquidation risk.
# See results/TSMOM_SIZING_FINDINGS.md.
DEPLOY = TsmomParams(lookback=720, vol_window=336, target_vol=0.20,
                     max_leverage=1.0, rebalance=24)


def _positive_float(name: str):
    def parse(value: str) -> float:
        parsed = float(value)
        if not math.isfinite(parsed) or parsed <= 0:
            raise argparse.ArgumentTypeError(f"{name} must be finite and positive")
        return parsed
    return parse


def _positive_int(name: str):
    def parse(value: str) -> int:
        parsed = int(value)
        if parsed <= 0:
            raise argparse.ArgumentTypeError(f"{name} must be positive")
        return parsed
    return parse


def _missing_symbols(data: dict, symbols: list[str]) -> list[str]:
    return [symbol for symbol in symbols if symbol not in data]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/cache")
    ap.add_argument("--symbols", nargs="+", default=MAJORS)
    ap.add_argument("--timeframe", default=TIMEFRAME)
    ap.add_argument("--equity", type=_positive_float("equity"), default=10_000.0)
    ap.add_argument("--lookback", type=_positive_int("lookback"), default=DEPLOY.lookback)
    ap.add_argument("--rebalance", type=_positive_int("rebalance"), default=DEPLOY.rebalance)
    args = ap.parse_args()

    data = load_multiple_csv(args.dir, args.symbols, args.timeframe)
    missing = _missing_symbols(data, args.symbols)
    if missing:
        print(f"Missing cached OHLCV for: {', '.join(missing)}")
        return 1

    params = TsmomParams(lookback=args.lookback, vol_window=DEPLOY.vol_window,
                         target_vol=DEPLOY.target_vol, max_leverage=DEPLOY.max_leverage,
                         rebalance=args.rebalance)
    targets = latest_target_positions(data, params)
    capital_per_leg = args.equity / max(len(targets), 1)

    print(f"\nTSMOM TARGET POSITIONS — lb={params.lookback}, vol-target "
          f"{params.target_vol:.0%}, lev cap {params.max_leverage}, rebalance "
          f"{params.rebalance} bars\nequity ${args.equity:,.0f}  "
          f"(equal-capital ${capital_per_leg:,.0f}/leg)\n" + "=" * 78)
    print(f"  {'asset':<16} {'as-of (UTC)':<20} {'dir':>5} {'weight':>7} "
          f"{'target':>8} {'notional$':>12}")
    for sym, t in targets.items():
        side = "LONG" if t["position"] > 0 else "SHORT" if t["position"] < 0 else "FLAT"
        notional = capital_per_leg * t["position"]
        print(f"  {sym:<16} {str(t['asof']):<20} {t['direction']:>+5.2f} "
              f"{t['weight']:>7.2f} {t['position']:>+8.2f} {notional:>+12,.0f}  {side}")
    print("=" * 78)
    print("Target only — does not place orders. Diff against your live position to\n"
          "get the order; review LIVE_CHECKLIST (edge_gate gate) before any deploy.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
