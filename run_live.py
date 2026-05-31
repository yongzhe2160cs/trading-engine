#!/usr/bin/env python3
"""
LIVE trading runner — uses real funds on Bybit mainnet.

⚠️  Only run after forward test validates the strategy.
⚠️  Set TESTNET=false in .env to enable mainnet.

Usage:
  python run_live.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from live.trader import run_live
from utils.logger import get_logger

log = get_logger("run_live")

if __name__ == "__main__":
    log.info("[bold red]⚠  LIVE MAINNET MODE — REAL FUNDS AT RISK ⚠[/bold red]")
    confirm = input("Type 'YES' to confirm: ")
    if confirm.strip() != "YES":
        log.info("Aborted.")
        sys.exit(0)
    run_live(testnet=False)
