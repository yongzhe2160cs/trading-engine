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
    SYMBOLS, TIMEFRAME, STRATEGY, RISK, POLL_INTERVAL_SEC
)
from config.validate import print_validation_report, ConfigError
from data.fetcher import fetch_ohlcv
from strategy.indicators import add_indicators
from strategy.signals import generate_signals
from risk.manager import RiskManager, Position
from execution.broker import Broker
from live.state import save_state, load_state, clear_state
from live.reconcile import reconcile
from live.heartbeat import write_heartbeat, clear_heartbeat
from utils.notifier import notify, alert_circuit_breaker, alert_order_placed, alert_error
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
    def __init__(self, symbols=SYMBOLS, timeframe=TIMEFRAME, testnet=True, broker=None,
                 mode="live"):
        self.symbols   = symbols
        self.timeframe = timeframe
        self.mode      = mode      # "live" | "paper" — surfaced in the heartbeat
        # broker is injectable for testing (mock); defaults to the live Bybit broker
        self.broker    = broker if broker is not None else Broker(testnet=testnet)
        equity         = self.broker.get_equity() or 10_000.0
        self.risk      = RiskManager(equity=equity)

        # Restore position state from previous run
        saved_positions = load_state()
        for sym, pos in saved_positions.items():
            if sym in self.symbols:
                self.risk.open_positions[sym] = pos
                log.info(f"  Restored: {sym} {pos.side} @ {pos.entry:.4f} "
                         f"SL={pos.sl:.4f} BE={pos.be_triggered}")

        # Validate configuration before any trading
        if not print_validation_report(STRATEGY, RISK):
            raise ConfigError("Config validation failed — fix errors before going live")

        log.info(f"LiveTrader started | equity={equity:.2f} USDT | testnet={testnet}")
        log.info(f"Symbols: {symbols} | TF: {timeframe}")

        # Reconcile restored state with live exchange data
        self._sync_with_exchange()

    def _sync_with_exchange(self) -> None:
        """
        Reconcile our in-memory position state with what Bybit actually reports,
        trusting the exchange as the source of truth (clears stale state, adopts
        orphan positions, fixes side/size drift). Delegates to live.reconcile so
        the same logic is unit-tested and reused by the health monitor.
        """
        report = reconcile(self.risk, self.broker, self.symbols, persist=True)
        log.info(report.summary())

    def run(self):
        global _running
        while _running:
            try:
                self._tick()
            except Exception as e:
                log.error(f"Tick error: {e}", exc_info=True)
                alert_error("tick", str(e))
            log.info(f"Sleeping {POLL_INTERVAL_SEC}s until next tick…")
            for _ in range(POLL_INTERVAL_SEC):
                if not _running:
                    break
                time.sleep(1)
        log.info("[bold]LiveTrader stopped cleanly[/bold]")
        clear_heartbeat()   # a stopped loop must not look alive to the monitor
        if not self.risk.open_positions:
            clear_state()

    def _tick(self):
        # Update equity
        equity = self.broker.get_equity()
        if equity > 0:
            self.risk.update_equity(equity)

        log.info(f"Tick @ {datetime.now(timezone.utc).isoformat()} | "
                 f"equity={self.risk.equity:.2f} | dd={self.risk.drawdown:.2%}")

        for sym in self.symbols:
            self._process_symbol(sym)

        # Heartbeat: stamp end-of-tick so the health monitor can detect a
        # stalled/dead loop. Written last so it only beats after a full tick.
        write_heartbeat({
            "mode":           self.mode,
            "equity":         round(self.risk.equity, 2),
            "drawdown":       round(self.risk.drawdown, 4),
            "open_positions": len(self.risk.open_positions),
            "symbols":        list(self.symbols),
            "halted":         self.risk._halted,
        })

    def _record_close(self, symbol: str, pos, exit_price: float) -> None:
        """Close a position in our state and update the risk-manager streak /
        per-symbol-daily-loss trackers. Without this the consecutive-loss and
        per-symbol-daily-loss circuit breakers never fire in live trading.

        exit_price is an estimate (the latest candle close) — the exchange may
        have filled at SL/TP — but the sign/magnitude is sufficient to drive the
        circuit breakers. The authoritative PnL is reflected in account equity.
        """
        direction = 1 if pos.side == "long" else -1
        pnl = direction * (exit_price - pos.entry) * pos.size
        self.risk.record_trade_result(pnl)
        self.risk.record_trade_pnl(symbol, pnl)
        self.risk.close_position(symbol)
        save_state(self.risk)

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
                self._record_close(symbol, pos, float(current["close"]))
                log.info(f"[cyan]{symbol} position closed by exchange[/cyan]")
                return

            # Signal flip → close manually
            if (pos.side == "long" and last["signal"] == -1) or \
               (pos.side == "short" and last["signal"] == 1):
                self.broker.close_position(symbol, pos.side, pos.size)
                self._record_close(symbol, pos, float(current["close"]))
                log.info(f"[cyan]{symbol} signal-flip exit[/cyan]")
                return

            # Trailing stop update
            atr_now = last["atr"]
            if STRATEGY.trail_enable and not pd.isna(atr_now) and atr_now > 0 and pos.sl_dist > 0:
                price = current["close"]
                new_sl = pos.sl
                if pos.side == "long":
                    pos.best_price = max(pos.best_price or pos.entry, price)
                    if not pos.be_triggered:
                        if pos.best_price >= pos.entry + STRATEGY.trail_be_r * pos.sl_dist:
                            new_sl = max(pos.sl, pos.entry)
                            pos.be_triggered = True
                    if pos.be_triggered:
                        trail_sl = pos.best_price - STRATEGY.trail_atr_mult * atr_now
                        new_sl = max(new_sl, trail_sl)
                else:  # short
                    pos.best_price = min(pos.best_price or pos.entry, price)
                    if not pos.be_triggered:
                        if pos.best_price <= pos.entry - STRATEGY.trail_be_r * pos.sl_dist:
                            new_sl = min(pos.sl, pos.entry)
                            pos.be_triggered = True
                    if pos.be_triggered:
                        trail_sl = pos.best_price + STRATEGY.trail_atr_mult * atr_now
                        new_sl = min(new_sl, trail_sl)

                if abs(new_sl - pos.sl) > 0.0001:
                    if self.broker.update_stop_loss(symbol, new_sl):
                        log.info(f"[yellow]{symbol} trailing SL: {pos.sl:.4f} → {new_sl:.4f} "
                                 f"(BE={pos.be_triggered})[/yellow]")
                        pos.sl = new_sl
                        save_state(self.risk)   # persist updated SL
            return

        # ── Check for new entry ────────────────────────────────────────
        ok, reason = self.risk.can_trade(symbol=symbol)
        if not ok:
            log.info(f"Trade blocked ({reason}) for {symbol}")
            if "limit" in reason or "drawdown" in reason or "daily" in reason:
                alert_circuit_breaker(reason, self.risk.daily_pnl_pct)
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

        # ADX-strength size scaling — mirror the backtest engine, which passes
        # the bar's ADX so size_position can scale up in strong trends. Without
        # this, ADX scaling is silently disabled live and live sizing diverges
        # from the backtest.
        adx_val = last.get("adx")
        adx_arg = None if (adx_val is None or pd.isna(adx_val)) else float(adx_val)
        size = self.risk.size_position(entry_est, sl, symbol=symbol, adx_value=adx_arg)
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
                symbol       = symbol,
                side         = side,
                entry        = entry_est,
                sl           = sl,
                tp           = tp,
                size         = size,
                entry_time   = datetime.now(timezone.utc),
                sl_dist      = abs(entry_est - sl),
                best_price   = entry_est,
                be_triggered = False,
            ))
            save_state(self.risk)   # persist new position immediately
            alert_order_placed(symbol, side, size, entry_est, sl, tp)


def run_live(testnet: bool = True, preflight: bool = True):
    """
    Build the live Bybit broker, run the pre-flight checklist (unless disabled),
    then start the trading loop. A failed pre-flight raises PreflightError and
    the loop never starts.
    """
    broker = Broker(testnet=testnet)
    if preflight:
        from live.preflight import assert_preflight
        assert_preflight(broker)
    trader = LiveTrader(testnet=testnet, broker=broker)
    trader.run()
