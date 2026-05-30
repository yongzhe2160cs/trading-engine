#!/usr/bin/env python3
"""Plan or execute one guarded TSMOM daily rebalance."""
from __future__ import annotations

import argparse
import math
import sys

import pandas as pd

from analysis.tsmom_gate import DEPLOY, MAJORS, SOL, deploy_gate
from data.csv_loader import load_multiple_csv
from execution.broker import Broker
from live.tsmom_trader import TsmomTrader


def _bounded_int(name: str, low: int, high: int):
    def parse(value: str) -> int:
        parsed = int(value)
        if not low <= parsed <= high:
            raise argparse.ArgumentTypeError(f"{name} must be between {low} and {high}")
        return parsed
    return parse


def _positive_float(name: str):
    def parse(value: str) -> float:
        parsed = float(value)
        if not math.isfinite(parsed) or parsed <= 0:
            raise argparse.ArgumentTypeError(f"{name} must be positive")
        return parsed
    return parse


def _stale_symbols(data: dict, now: pd.Timestamp, max_age_hours: float) -> list[str]:
    stale = []
    for symbol, df in data.items():
        if df.empty:
            stale.append(symbol)
            continue
        age_hours = (now - df.index[-1]).total_seconds() / 3600
        if not math.isfinite(age_hours) or age_hours < -(5 / 60) or age_hours > max_age_hours:
            stale.append(symbol)
    return stale


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/cache")
    ap.add_argument("--execute", action="store_true",
                    help="submit orders; default is a dry-run plan")
    ap.add_argument("--mainnet", action="store_true")
    ap.add_argument("--confirm-live", default="",
                    help="required value YES for mainnet execution")
    ap.add_argument("--n-boot", type=_bounded_int("n-boot", 100, 10_000), default=1000)
    ap.add_argument("--max-data-age-hours", type=_positive_float("max-data-age-hours"),
                    default=2.0)
    args = ap.parse_args()

    if args.execute and args.mainnet and args.confirm_live != "YES":
        print("Refusing mainnet execution: pass --confirm-live YES explicitly.")
        return 2

    data = load_multiple_csv(args.dir, MAJORS, "1h")
    if SOL not in data or len(data) != len(MAJORS):
        print("Need cached 1h OHLCV for BTC, ETH, and SOL.")
        return 1
    now = pd.Timestamp.now(tz="UTC")
    stale = _stale_symbols(data, now, args.max_data_age_hours)
    if stale:
        print(f"Refusing stale OHLCV data for: {', '.join(stale)}")
        return 1
    try:
        gate = deploy_gate(data, DEPLOY, n_boot=args.n_boot)
    except ValueError as e:
        print(f"Invalid deploy-gate configuration: {e}")
        return 2
    if not gate["passed"]:
        print("TSMOM deploy gate failed. Refusing to create an execution plan.")
        return 1

    broker = Broker(testnet=not args.mainnet)
    equity = broker.get_equity()
    if equity <= 0:
        print("Could not read positive exchange equity.")
        return 1
    try:
        orders = TsmomTrader(broker, execute=args.execute).rebalance(data, equity)
    except (RuntimeError, ValueError) as e:
        print(f"TSMOM rebalance refused: {e}")
        return 1
    mode = "EXECUTED" if args.execute else "DRY RUN"
    print(f"TSMOM {mode}: {len(orders)} rebalance order(s)")
    for order in orders:
        print(f"  {order.side.upper():4} {order.size:.4f} {order.symbol} "
              f"(current={order.current_contracts:+.4f}, target={order.target_contracts:+.4f}, "
              f"reduce_only={order.reduce_only})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
