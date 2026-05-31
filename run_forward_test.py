#!/usr/bin/env python3
"""
Forward test runner — paper trades on Bybit TESTNET.

Usage:
  python run_forward_test.py [--duration-hours 48]

Set BYBIT_API_KEY and BYBIT_API_SECRET in .env (testnet keys).
Bybit testnet: https://testnet.bybit.com
"""
import argparse
import math
import sys
import time
from pathlib import Path
from datetime import datetime, timezone

sys.path.insert(0, str(Path(__file__).parent))

from live.trader import LiveTrader
from utils.logger import get_logger

log = get_logger("forward_test")
MAX_DURATION_HOURS = 24 * 365


def duration_hours_arg(value):
    try:
        normalized = float(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError("duration-hours must be a number") from exc
    if not math.isfinite(normalized) or not 0 <= normalized <= MAX_DURATION_HOURS:
        raise argparse.ArgumentTypeError(
            f"duration-hours must be between 0 and {MAX_DURATION_HOURS}")
    return normalized


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration-hours", type=duration_hours_arg, default=0,
                    help="Run for N hours then stop (0 = run forever)")
    args = ap.parse_args()

    log.info("[bold green]Starting forward test on Bybit TESTNET[/bold green]")
    log.info("Make sure BYBIT_API_KEY / BYBIT_API_SECRET are set in .env")
    log.info("Get testnet keys at: https://testnet.bybit.com/app/user/api-management\n")

    trader = LiveTrader(testnet=True)

    if args.duration_hours > 0:
        end_time = time.time() + args.duration_hours * 3600
        log.info(f"Running for {args.duration_hours}h (until {datetime.fromtimestamp(end_time)})")
        import threading
        def stopper():
            while time.time() < end_time:
                time.sleep(10)
            import signal
            import os
            os.kill(os.getpid(), signal.SIGTERM)
        t = threading.Thread(target=stopper, daemon=True)
        t.start()

    trader.run()


if __name__ == "__main__":
    main()
