#!/usr/bin/env python3
"""
PAPER trading runner — real live market data, NO real orders.

Runs the exact same strategy + risk + trailing logic as the live loop, but
against Bybit *public* market data (no API keys required) using a simulated
broker (``live.paper.PaperBroker``). Every signal and would-be trade is logged,
with a UTC timestamp, to ``logs/paper_trades.log`` and the console.

This is the safe way to watch the strategy run on live data before risking
funds. Stop it any time with Ctrl-C.

Usage:
  python run_paper.py                  # mainnet public data, $10k paper equity
  python run_paper.py --equity 5000
  python run_paper.py --testnet        # use testnet public data instead
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import live.trader as lt
from live.trader import LiveTrader
from live.paper import PaperBroker
from data.fetcher import fetch_ohlcv as _fetch_ohlcv
from utils.logger import get_logger

log = get_logger("run_paper")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Paper trading on live public data (no orders)")
    ap.add_argument(
        "--equity",
        type=float,
        default=10_000.0,
        help="starting paper equity in USDT (default 10000)",
    )
    ap.add_argument(
        "--testnet",
        action="store_true",
        help="use Bybit testnet public data (default: mainnet public)",
    )
    args = ap.parse_args(argv)

    broker = PaperBroker(initial_equity=args.equity, testnet=args.testnet)

    # Route the loop's OHLCV fetch through the SAME keyless public exchange the
    # paper broker uses for prices, so signals and fills see consistent data and
    # no API credentials are ever required.
    public_ex = broker._public_exchange()
    lt.fetch_ohlcv = lambda symbol, timeframe, since_days=60: _fetch_ohlcv(
        symbol, timeframe, since_days, exchange=public_ex
    )

    log.info(
        "[bold magenta]── PAPER TRADING — live data, simulated fills, no real orders ──[/bold magenta]"
    )
    log.info(
        f"Starting paper equity: {args.equity:.2f} USDT | "
        f"data: {'testnet' if args.testnet else 'mainnet'} public"
    )

    trader = LiveTrader(broker=broker, mode="paper")
    trader.run()

    # Final paper-trading summary.
    n = len(broker.fills)
    log.info(
        f"[bold]Paper session ended[/bold] | fills: {n} | "
        f"realised PnL: {broker.realized_pnl:+.2f} USDT | "
        f"final equity: {broker.equity:.2f} USDT"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
