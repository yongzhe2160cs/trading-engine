#!/usr/bin/env python3
"""Run the guarded TSMOM daily-rebalance daemon.

Unlike ``run_tsmom_live.py`` (a single plan/execute command), this starts a
long-running loop that rebalances once per UTC day, persists its book and
circuit-breaker state across restarts, reconciles against the exchange on
startup, and gates every rebalance behind the RiskManager breakers and a manual
kill-switch file.

Examples:
    # Dry-run daemon on testnet, rebalancing at 00:00 UTC
    python run_tsmom_daemon.py

    # One guarded rebalance now, then exit (cron-friendly)
    python run_tsmom_daemon.py --once

    # Live mainnet execution (explicit confirmation required)
    python run_tsmom_daemon.py --execute --mainnet --confirm-live YES
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace

import pandas as pd

from analysis.tsmom_gate import DEPLOY, MAJORS, SOL, deploy_gate
from data.csv_loader import load_multiple_csv
from execution.broker import Broker
from live.tsmom_daemon import TsmomDaemon
from utils.logger import get_logger

log = get_logger("run_tsmom_daemon")


def make_data_provider(data_dir: str, max_age_hours: float):
    """A data provider that loads cached 1h OHLCV and refuses stale data."""

    def provider() -> dict:
        data = load_multiple_csv(data_dir, MAJORS, "1h")
        if SOL not in data or len(data) != len(MAJORS):
            raise RuntimeError("Need cached 1h OHLCV for BTC, ETH, and SOL")
        now = pd.Timestamp.now(tz="UTC")
        stale = [
            sym
            for sym, df in data.items()
            if (now - df.index[-1]).total_seconds() > max_age_hours * 3600
        ]
        if stale:
            raise RuntimeError(f"Stale OHLCV for: {', '.join(stale)}")
        return data

    return provider


def make_gate(n_boot: int):
    """A pre-trade check that re-runs the TSMOM deploy gate each rebalance."""

    def gate(data: dict) -> tuple[bool, str]:
        result = deploy_gate(data, DEPLOY, n_boot=n_boot)
        return bool(result.get("passed")), "deploy gate failed"

    return gate


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", default="data/cache")
    ap.add_argument("--execute", action="store_true", help="submit live orders (default: dry run)")
    ap.add_argument("--mainnet", action="store_true")
    ap.add_argument("--confirm-live", default="", help="required value YES for mainnet execution")
    ap.add_argument("--hour", type=int, default=0, help="UTC hour to rebalance (0-23)")
    ap.add_argument(
        "--sizing-mode",
        choices=("equal", "mvo", "risk-parity"),
        default="equal",
        help="portfolio weighting across the TSMOM sleeves (default: equal/1-N)",
    )
    ap.add_argument(
        "--dynamic-risk",
        action="store_true",
        help="apply the vol-regime/drawdown/correlation gross-exposure overlays to sizing",
    )
    ap.add_argument(
        "--weight-window",
        type=int,
        default=720,
        help="trailing window (bars) for the mvo/risk-parity optimiser",
    )
    ap.add_argument(
        "--w-max", type=float, default=0.6, help="per-sleeve weight cap (mvo/risk-parity)"
    )
    ap.add_argument(
        "--turnover-lambda",
        type=float,
        default=0.0,
        help="turnover penalty for the optimiser (0 = off)",
    )
    ap.add_argument(
        "--maker-first",
        action="store_true",
        help="rest rebalance legs as PostOnly maker limits, falling back to market "
        "(captures the maker fee/spread saving)",
    )
    ap.add_argument(
        "--maker-attempts",
        type=int,
        default=3,
        help="passive PostOnly re-quote attempts before the market fallback",
    )
    ap.add_argument(
        "--maker-wait",
        type=float,
        default=10.0,
        help="seconds to rest each PostOnly limit before re-quoting",
    )
    ap.add_argument(
        "--maker-max-chase-bps",
        type=float,
        default=None,
        help="never re-quote the passive leg more than this many bps from the "
        "arrival mid (adverse-selection chase cap; off by default)",
    )
    ap.add_argument(
        "--maker-adverse-drift-bps",
        type=float,
        default=None,
        help="cross the remainder as a taker if the mid drifts this far against "
        "the order (early adverse-drift cross; off by default)",
    )
    ap.add_argument(
        "--book-target-vol",
        type=float,
        default=None,
        help="annualised book-level vol target (constant ex-ante portfolio vol; off by default)",
    )
    ap.add_argument(
        "--book-vol-window",
        type=int,
        default=168,
        help="bars for the realised book-vol estimate behind --book-target-vol",
    )
    ap.add_argument(
        "--book-lev-max",
        type=float,
        default=2.0,
        help="cap on the book-level leverage scalar",
    )
    ap.add_argument("--once", action="store_true", help="run one rebalance then exit")
    ap.add_argument("--no-gate", action="store_true", help="skip the deploy-gate pre-trade check")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--max-data-age-hours", type=float, default=2.0)
    args = ap.parse_args()

    if args.execute and args.mainnet and args.confirm_live != "YES":
        print("Refusing mainnet execution: pass --confirm-live YES explicitly.")
        return 2

    # Book-level vol targeting is off unless --book-target-vol is passed; when it
    # is, clone the validated DEPLOY config with the book-vol fields set.
    params = DEPLOY
    if args.book_target_vol is not None:
        params = replace(
            DEPLOY,
            book_target_vol=args.book_target_vol,
            book_vol_window=args.book_vol_window,
            book_lev_max=args.book_lev_max,
        )

    broker = Broker(testnet=not args.mainnet)
    daemon = TsmomDaemon(
        broker,
        data_provider=make_data_provider(args.dir, args.max_data_age_hours),
        symbols=MAJORS,
        execute=args.execute,
        params=params,
        sizing_mode=args.sizing_mode,
        dynamic_risk=args.dynamic_risk,
        weight_window=args.weight_window,
        w_max=args.w_max,
        turnover_lambda=args.turnover_lambda,
        maker_first=args.maker_first,
        maker_attempts=args.maker_attempts,
        maker_wait_seconds=args.maker_wait,
        maker_max_chase_bps=args.maker_max_chase_bps,
        maker_adverse_drift_bps=args.maker_adverse_drift_bps,
        rebalance_hour_utc=args.hour,
        pre_trade_check=None if args.no_gate else make_gate(args.n_boot),
    )

    if args.once:
        result = daemon.rebalance_once()
        mode = "EXECUTED" if result["executed"] else "DRY RUN / BLOCKED"
        print(f"TSMOM {mode}: {len(result['orders'])} order(s); reason={result['reason'] or 'ok'}")
        for order in result["orders"]:
            print(
                f"  {order.side.upper():4} {order.size:.4f} {order.symbol} "
                f"(current={order.current_contracts:+.4f}, target={order.target_contracts:+.4f})"
            )
        return 0

    daemon.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
