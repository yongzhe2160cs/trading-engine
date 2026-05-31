#!/usr/bin/env python3
"""Plan or execute one guarded TSMOM daily rebalance."""

from __future__ import annotations

import argparse
import sys

import pandas as pd

from typing import Any, cast

from analysis.tsmom_gate import MAJORS, SOL, deploy_gate
from config.profiles import PROFILE_NAMES
from config.settings import (
    TSMOM_DEPLOY_PARAMS,
    TSMOM_GATE_N_BOOT,
    TSMOM_MAX_DATA_AGE_HOURS,
    apply_profile,
)
from data.csv_loader import load_multiple_csv
from execution.broker import Broker
from live.tsmom_trader import TsmomTrader
from strategy.tsmom import TsmomParams


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/cache")
    ap.add_argument(
        "--execute", action="store_true", help="submit orders; default is a dry-run plan"
    )
    ap.add_argument("--mainnet", action="store_true")
    ap.add_argument("--confirm-live", default="", help="required value YES for mainnet execution")
    ap.add_argument("--n-boot", type=int, default=TSMOM_GATE_N_BOOT)
    ap.add_argument("--max-data-age-hours", type=float, default=TSMOM_MAX_DATA_AGE_HOURS)
    ap.add_argument(
        "--profile",
        choices=list(PROFILE_NAMES),
        default=None,
        help="Apply a named config profile (conservative/aggressive/testnet) before trading",
    )
    ap.add_argument(
        "--sizing-mode",
        choices=["equal", "mvo", "risk-parity"],
        default="equal",
        help="How equity is split across the BTC/ETH/SOL TSMOM sleeves",
    )
    ap.add_argument(
        "--dynamic-risk",
        action="store_true",
        help="Apply the dynamic-risk overlays (vol-regime, drawdown, correlation)",
    )
    args = ap.parse_args()

    if args.execute and args.mainnet and args.confirm_live != "YES":
        print("Refusing mainnet execution: pass --confirm-live YES explicitly.")
        return 2

    # Apply the selected profile, then build the deploy params from the (possibly
    # overridden) config so the gate and the trader use identical parameters.
    profile = apply_profile(args.profile)
    if profile is not None:
        print(f"Profile: {profile.name} — {profile.description}")
    deploy = TsmomParams(**cast("dict[str, Any]", TSMOM_DEPLOY_PARAMS))

    data = load_multiple_csv(args.dir, MAJORS, "1h")
    if SOL not in data or len(data) != len(MAJORS):
        print("Need cached 1h OHLCV for BTC, ETH, and SOL.")
        return 1
    now = pd.Timestamp.now(tz="UTC")
    stale = [
        symbol
        for symbol, df in data.items()
        if (now - df.index[-1]).total_seconds() > args.max_data_age_hours * 3600
    ]
    if stale:
        print(f"Refusing stale OHLCV data for: {', '.join(stale)}")
        return 1
    gate = deploy_gate(data, deploy, n_boot=args.n_boot)
    if not gate["passed"]:
        print("TSMOM deploy gate failed. Refusing to create an execution plan.")
        return 1

    broker = Broker(testnet=not args.mainnet)
    equity = broker.get_equity()
    if equity <= 0:
        print("Could not read positive exchange equity.")
        return 1
    trader = TsmomTrader(
        broker,
        params=deploy,
        execute=args.execute,
        sizing_mode=args.sizing_mode,
        dynamic_risk=args.dynamic_risk,
    )
    orders = trader.rebalance(data, equity)
    mode = "EXECUTED" if args.execute else "DRY RUN"
    print(
        f"TSMOM {mode} [sizing={args.sizing_mode}"
        f"{', dynamic-risk' if args.dynamic_risk else ''}"
        f", risk_scale={trader.last_risk_scale:.2f}]: {len(orders)} rebalance order(s)"
    )
    for order in orders:
        print(
            f"  {order.side.upper():4} {order.size:.4f} {order.symbol} "
            f"(current={order.current_contracts:+.4f}, target={order.target_contracts:+.4f})"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
