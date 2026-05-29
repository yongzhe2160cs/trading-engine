"""
Live / paper trading loop.

Runs on a configurable polling interval (default: every closed candle = 1h).
On each tick:
  1. Fetch latest OHLCV (rolling window)
  2. Compute indicators + signals
  3. Check open positions (SL/TP managed by exchange; we just track state)
  4. Enter new positions if signal fires and risk checks pass
"""
import time
import signal as _signal
import pandas as pd
from datetime import datetime, timezone

from config.settings import (
    SYMBOLS, TIMEFRAME, STRATEGY, POLL_INTERVAL_SEC
)
from data.fetcher import fetch_ohlcv
from strategy.indicators import add_indicators
from strategy.signals import generate_signals
from risk.manager import RiskManager, Position
from execution.broker import Broker
from utils.logger import get_logger

log = get_logger("live_trader")

# ── Graceful shutdown ─────────────────────────────────────────────────────────
_running = True

def _handle_sigterm(signum, frame):
    global _running
    log.warning("[yellow]Shutdown signal received — stopping after current tick[/yellow]")
    _running = False

_signal.signal(_signal.SIGTERM, _handle_sigterm)
_signal.signal(_signal.SIGINT, _handle_sigterm)


# ── Main loop ─────────────────────────────────────────────────────────────────

class LiveTrader:
    def __init__(self, symbols=SYMBOLS, timeframe=TIMEFRAME, testnet=True):
        self.symbols   = symbols
        self.timeframe = timeframe
        self.broker    = Broker(testnet=testnet)
        equity         = self.broker.get_equity() or 10_000.0
        self.risk      = RiskManager(equity=equity)
        log.info(f"LiveTrader started | equity={equity:.2f} USDT | testnet={testnet}")
        log.info(f"Symbols: {symbols} | TF: {timeframe}")

    def run(self):
        global _running
        while _running:
            try:
                self._tick()
            except Exception as e:
                log.error(f"Tick error: {e}", exc_info=True)
            log.info(f"Sleeping {POLL_INTERVAL_SEC}s until next tick…")
            for _ in range(POLL_INTERVAL_SEC):
                if not _running:
                    break
                time.sleep(1)
        log.info("[bold]LiveTrader stopped cleanly[/bold]")

    def _tick(self):
        # Update equity
        equity = self.broker.get_equity()
        if equity > 0:
            self.risk.update_equity(equity)

        log.info(f"Tick @ {datetime.now(timezone.utc).isoformat()} | "
                 f"equity={self.risk.equity:.2f} | dd={self.risk.drawdown:.2%}")

        for sym in self.symbols:
            self._process_symbol(sym)

    def _process_symbol(self, symbol: str):
        # Fetch recent candles
        try:
            df = fetch_ohlcv(symbol, self.timeframe, since_days=60)
        except Exception as e:
            log.warning(f"Data fetch failed {symbol}: {e}")
            return

        df = add_indicators(df, STRATEGY)
        sig = generate_signals(df, STRATEGY)
        df = df.join(sig[["signal", "sl_price", "tp_price"]], how="inner")

        last = df.iloc[-2]   # last CLOSED candle
        current = df.iloc[-1]

        # ── Check existing position ────────────────────────────────────
        if symbol in self.risk.open_positions:
            pos = self.risk.open_positions[symbol]
            # Check if SL/TP was already hit by the exchange
            live_pos = self.broker.get_position(symbol)
            if live_pos is None:
                self.risk.close_position(symbol)
                log.info(f"[cyan]{symbol} position closed by exchange[/cyan]")
                return

            # Signal flip → close manually
            if (pos.side == "long" and last["signal"] == -1) or \
               (pos.side == "short" and last["signal"] == 1):
                self.broker.close_position(symbol, pos.side, pos.size)
                self.risk.close_position(symbol)
                log.info(f"[cyan]{symbol} signal-flip exit[/cyan]")
            return

        # ── Check for new entry ────────────────────────────────────────
        ok, reason = self.risk.can_trade()
        if not ok:
            log.info(f"Trade blocked ({reason}) for {symbol}")
            return

        sig_val = last["signal"]
        if sig_val == 0:
            return

        side      = "long" if sig_val == 1 else "short"
        entry_est = current["open"]        # next candle open estimate
        sl        = last["sl_price"]
        tp        = last["tp_price"]

        if pd.isna(sl) or pd.isna(tp):
            return

        if not self.risk.check_rrr(entry_est, sl, tp, side):
            return

        size = self.risk.size_position(entry_est, sl)
        if size <= 0:
            return

        ccxt_side = "buy" if side == "long" else "sell"
        order = self.broker.place_order(
            symbol     = symbol,
            side       = ccxt_side,
            size       = size,
            sl_price   = sl,
            tp_price   = tp,
            limit_price= entry_est,
        )
        if order:
            self.risk.register_position(Position(
                symbol     = symbol,
                side       = side,
                entry      = entry_est,
                sl         = sl,
                tp         = tp,
                size       = size,
                entry_time = datetime.now(timezone.utc),
            ))


def run_live(testnet: bool = True):
    trader = LiveTrader(testnet=testnet)
    trader.run()
