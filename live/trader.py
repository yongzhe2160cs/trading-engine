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
import math
import signal as _signal
import pandas as pd
from datetime import datetime, timezone

from config.settings import (
    SYMBOLS, TIMEFRAME, STRATEGY, RISK, POLL_INTERVAL_SEC, ENTRY_ORDER_TTL_SEC,
    PENDING_CLOSE_TTL_SEC, ORDER_TYPE, SLIPPAGE_BPS, TAKER_FEE_BPS, MAKER_FEE_BPS,
    FUNDING_BPS,
)
from config.validate import print_validation_report, validate_execution_config, ConfigError
from data.fetcher import fetch_ohlcv
from strategy.indicators import add_indicators
from strategy.signals import generate_signals
from risk.manager import RiskManager, Position
from execution.broker import Broker, PositionQuery, PositionStatus
from live.state import save_state, load_snapshot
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
    def __init__(self, symbols=SYMBOLS, timeframe=TIMEFRAME, testnet=True, broker=None):
        self.symbols   = symbols
        self.timeframe = timeframe

        # Validate configuration before touching the exchange.
        if not print_validation_report(STRATEGY, RISK):
            raise ConfigError("Config validation failed — fix errors before going live")
        validate_execution_config(
            ORDER_TYPE, POLL_INTERVAL_SEC, ENTRY_ORDER_TTL_SEC, PENDING_CLOSE_TTL_SEC,
            SLIPPAGE_BPS, TAKER_FEE_BPS, MAKER_FEE_BPS, FUNDING_BPS,
            raise_on_error=True,
        )

        # broker is injectable for testing (mock); defaults to the live Bybit broker
        self.broker    = broker if broker is not None else Broker(testnet=testnet)
        broker_equity  = self.broker.get_equity()
        broker_equity_ok = (
            isinstance(broker_equity, (int, float))
            and not isinstance(broker_equity, bool)
            and math.isfinite(broker_equity)
            and broker_equity > 0
        )
        equity         = broker_equity if broker_equity_ok else 10_000.0
        self.risk      = RiskManager(equity=equity)
        self.pending_entries: dict[str, dict] = {}
        self.pending_closes: dict[str, dict] = {}
        self._state_save_alerted = False
        self._equity_read_alerted = False

        # Restore position state from previous run
        saved = load_snapshot()
        risk_snapshot_ok = self.risk.restore_snapshot(saved.get("risk", {}))
        if saved.get("load_error") or not risk_snapshot_ok:
            self.risk._halted = True
            notify("Live state snapshot could not be restored. Trading halted; reconcile "
                   "exchange positions and repair or remove the snapshot manually.",
                   level="critical")
            log.error(f"Live state snapshot restore failed; trading halted: "
                      f"{saved.get('load_error', 'invalid risk values')}")
        if broker_equity_ok:
            self.risk.update_equity(broker_equity)
        else:
            self.risk._halted = True
            self._equity_read_alerted = True
            notify("Exchange equity could not be read at startup. Trading halted until "
                   "broker connectivity and account state are verified.", level="critical")
            log.error(f"Invalid broker equity at startup: {broker_equity!r}; trading halted")
        self.pending_entries = saved.get("pending_entries", {})
        self.pending_closes = saved.get("pending_closes", {})
        saved_positions = saved.get("positions", {})
        for sym, pos in saved_positions.items():
            if sym in self.symbols:
                self.risk.open_positions[sym] = pos
                log.info(f"  Restored: {sym} {pos.side} @ {pos.entry:.4f} "
                         f"SL={pos.sl:.4f} BE={pos.be_triggered}")

        log.info(f"LiveTrader started | equity={equity:.2f} USDT | testnet={testnet}")
        log.info(f"Symbols: {symbols} | TF: {timeframe}")

        # Reconcile restored state with live exchange data
        self._sync_with_exchange()

    def _sync_with_exchange(self) -> None:
        """
        Reconcile our in-memory position state with what Bybit actually reports.
        Clears stale state entries (exchange closed while bot was offline) and
        warns about orphan positions (exchange open but bot has no record).
        """
        for sym in list(self.symbols):
            result   = self._position_state(sym)
            stored   = self.risk.open_positions.get(sym)

            if result.status == PositionStatus.UNKNOWN:
                log.warning(f"[yellow]{sym}: exchange position state unavailable; "
                            f"preserving local state[/yellow]")
                continue
            live_pos = result.position
            if result.status == PositionStatus.CLOSED and stored is not None:
                # Exchange has no position but we think we do — closed while offline
                log.warning(f"[yellow]{sym}: state had open position but exchange shows none "
                            f"— clearing stale state[/yellow]")
                self._record_unknown_close(sym, stored)

            elif result.status == PositionStatus.OPEN and stored is None:
                if sym in self.pending_entries:
                    self._confirm_pending(sym, live_pos)
                    continue
                # Exchange has a position but we have no record — orphan
                live_size = float(live_pos.get("contracts", 0) or 0)
                live_side = live_pos.get("side", "?")
                log.warning(f"[red]{sym}: orphan position on exchange "
                            f"({live_side} {live_size}) — no entry/SL/trail data. "
                            f"Manual review required.[/red]")
                notify(
                    f"⚠️ Orphan position detected: {sym} {live_side} {live_size}\n"
                    f"Bot has no entry/SL data. Close manually or accept unknown risk.",
                    level="critical",
                )
                self.risk._halted = True
                self._save_state()
        self._sync_pending_entries()

    def _save_state(self) -> None:
        if save_state(self.risk, self.pending_entries, self.pending_closes):
            return
        self.risk._halted = True
        if not self._state_save_alerted:
            self._state_save_alerted = True
            notify("Live state persistence failed. Trading halted; check disk and permissions.",
                   level="critical")
            log.error("Live state persistence failed; trading halted")

    def _position_state(self, symbol: str) -> PositionQuery:
        """Use explicit broker states, with compatibility for simple test brokers."""
        if hasattr(self.broker, "get_position_state"):
            return self.broker.get_position_state(symbol)
        try:
            pos = self.broker.get_position(symbol)
            return PositionQuery(PositionStatus.OPEN, pos) if pos else PositionQuery(PositionStatus.CLOSED)
        except Exception as e:
            return PositionQuery(PositionStatus.UNKNOWN, error=str(e))

    def _confirm_pending(self, symbol: str, live_pos: dict) -> bool:
        pending = self.pending_entries[symbol]
        order = self.broker.fetch_order(pending["order_id"], symbol) \
            if hasattr(self.broker, "fetch_order") else None
        status = str((order or {}).get("status", "")).lower()
        if status not in {"closed", "filled", "canceled", "cancelled"}:
            cancelled = hasattr(self.broker, "cancel_order") and \
                self.broker.cancel_order(pending["order_id"], symbol)
            if not cancelled:
                self.risk._halted = True
                if not pending.get("cancel_alerted"):
                    pending["cancel_alerted"] = True
                    notify(
                        f"{symbol}: entry partially filled but the open remainder could not "
                        f"be cancelled. Trading halted; manual exchange review required.",
                        level="critical",
                    )
                    log.error(f"{symbol}: pending entry remainder cancellation failed; halted")
                self._save_state()
                return False
        try:
            entry = float(live_pos.get("entryPrice") or live_pos.get("average")
                          or pending["entry"])
            size = float(live_pos.get("contracts") or live_pos.get("filled")
                         or pending["size"])
            sl = float(pending["sl"])
            tp = float(pending["tp"])
            side = pending["side"]
            values_ok = all(math.isfinite(value) and value > 0
                            for value in (entry, size, sl, tp))
            direction_ok = (side == "long" and sl < entry < tp) or \
                           (side == "short" and tp < entry < sl)
            if not values_ok or not direction_ok:
                raise ValueError("invalid fill price, size, stop, target, or side")
        except (KeyError, TypeError, ValueError) as e:
            self.risk._halted = True
            if not pending.get("fill_alerted"):
                pending["fill_alerted"] = True
                notify(f"{symbol}: entry fill details could not be validated. Trading halted; "
                       "manual exchange reconciliation required.", level="critical")
                log.error(f"{symbol}: invalid entry fill details: {e}; halted")
            self._save_state()
            return False
        self.pending_entries.pop(symbol)
        self.risk.register_position(Position(
            symbol=symbol, side=side, entry=entry,
            sl=sl, tp=tp, size=size,
            entry_time=datetime.now(timezone.utc), sl_dist=abs(entry - sl),
            best_price=entry, be_triggered=False,
        ))
        self._save_state()
        alert_order_placed(symbol, side, size, entry, sl, tp)
        log.info(f"[green]{symbol}: entry fill confirmed at {entry:.4f}[/green]")
        return True

    def _sync_pending_entries(self) -> None:
        """Promote accepted entries only after the exchange reports a real fill."""
        for symbol, pending in list(self.pending_entries.items()):
            result = self._position_state(symbol)
            if result.status == PositionStatus.OPEN:
                self._confirm_pending(symbol, result.position or {})
                continue
            if result.status == PositionStatus.UNKNOWN:
                continue
            order = self.broker.fetch_order(pending["order_id"], symbol) \
                if hasattr(self.broker, "fetch_order") else None
            status = str((order or {}).get("status", "")).lower()
            if status in {"canceled", "cancelled", "rejected", "expired"}:
                log.warning(f"{symbol}: pending entry {pending['order_id']} ended as {status}")
                self.pending_entries.pop(symbol, None)
                self._save_state()
                continue
            if status in {"closed", "filled"}:
                log.error(f"{symbol}: entry filled but no live position is visible; halting")
                self.risk._halted = True
                if not pending.get("missing_position_alerted"):
                    pending["missing_position_alerted"] = True
                    notify(f"{symbol}: filled entry has no visible live position. "
                           "Manual review required.", level="critical")
                self._save_state()
                continue
            age = self._pending_age_seconds(symbol, pending, "entry")
            if age is None:
                continue
            if pending.get("cancel_requested_at"):
                cancel_age = self._pending_age_seconds(
                    symbol, pending, "entry cancellation", "cancel_requested_at")
                if cancel_age is None:
                    continue
                if cancel_age >= ENTRY_ORDER_TTL_SEC and not pending.get("cancel_timeout_alerted"):
                    pending["cancel_timeout_alerted"] = True
                    self.risk._halted = True
                    notify(f"{symbol}: entry cancellation is still unresolved after "
                           f"{ENTRY_ORDER_TTL_SEC}s. Trading halted; manual reconciliation "
                           "required.", level="critical")
                    log.error(f"{symbol}: entry cancellation confirmation timed out; halted")
                    self._save_state()
                continue
            if age >= ENTRY_ORDER_TTL_SEC and not pending.get("cancel_requested_at") \
                    and hasattr(self.broker, "cancel_order"):
                if self.broker.cancel_order(pending["order_id"], symbol):
                    pending["cancel_requested_at"] = datetime.now(timezone.utc).isoformat()
                    log.warning(f"{symbol}: requested cancellation for stale entry "
                                f"{pending['order_id']}; awaiting exchange confirmation")
                    self._save_state()

    def run(self):
        global _running
        _running = True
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
        self._save_state()

    def request_stop(self) -> None:
        global _running
        _running = False

    def _tick(self):
        # Update equity
        equity = self.broker.get_equity()
        equity_ok = (
            isinstance(equity, (int, float))
            and not isinstance(equity, bool)
            and math.isfinite(equity)
            and equity > 0
        )
        if equity_ok:
            self.risk.update_equity(equity)
            self._equity_read_alerted = False
            self._save_state()
        else:
            self.risk._halted = True
            if not self._equity_read_alerted:
                notify("Exchange equity refresh failed. Trading halted until broker "
                       "connectivity and account state are verified.", level="critical")
                log.error(f"Invalid broker equity refresh: {equity!r}; trading halted")
                self._equity_read_alerted = True
                self._save_state()

        log.info(f"Tick @ {datetime.now(timezone.utc).isoformat()} | "
                 f"equity={self.risk.equity:.2f} | dd={self.risk.drawdown:.2%}")

        for sym in self.symbols:
            self._process_symbol(sym)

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
        self.pending_closes.pop(symbol, None)
        self._save_state()

    def _record_unknown_close(self, symbol: str, pos) -> None:
        """Close stale local state conservatively when the fill price is unknown."""
        self.risk.record_trade_result(-1.0)
        self.risk.close_position(symbol)
        self.pending_closes.pop(symbol, None)
        self._save_state()
        notify(f"{symbol}: position closed while bot was offline. Fill PnL is unknown; "
               f"counted as a loss for streak protection. Reconcile manually.",
               level="critical")

    def _pending_age_seconds(self, symbol: str, pending: dict, kind: str,
                             timestamp_key: str = "submitted_at") -> float | None:
        """Return pending-order age, halting conservatively on corrupt journals."""
        try:
            submitted = datetime.fromisoformat(pending[timestamp_key])
            if submitted.tzinfo is None:
                raise ValueError(f"{timestamp_key} must include a timezone")
            return (datetime.now(timezone.utc) - submitted).total_seconds()
        except (KeyError, TypeError, ValueError) as e:
            self.risk._halted = True
            alert_key = f"{kind}_timestamp_alerted"
            if not pending.get(alert_key):
                pending[alert_key] = True
                notify(f"{symbol}: pending {kind} journal has an invalid {timestamp_key} timestamp. "
                       "Trading halted; manual reconciliation required.", level="critical")
                log.error(f"{symbol}: invalid pending {kind} timestamp: {e}; halted")
            self._save_state()
            return None

    def _pending_close_active(self, symbol: str) -> bool:
        """Return True while a submitted close is awaiting exchange confirmation."""
        pending = self.pending_closes.get(symbol)
        if not pending:
            return False
        age = self._pending_age_seconds(symbol, pending, "close")
        if age is None:
            return True
        if age >= PENDING_CLOSE_TTL_SEC and not pending.get("alerted"):
            pending["alerted"] = True
            self.risk._halted = True
            self._save_state()
            notify(f"{symbol}: close request is still open after {PENDING_CLOSE_TTL_SEC}s. "
                   f"Trading halted; manual exchange review required.", level="critical")
            log.error(f"{symbol}: pending close exceeded TTL; trading halted")
        return True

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
        if len(df) < 2:
            log.warning(f"{symbol}: insufficient completed indicator rows ({len(df)})")
            return

        last = df.iloc[-2]   # last CLOSED candle
        current = df.iloc[-1]
        self._sync_pending_entries()
        if symbol in self.pending_entries:
            return

        # ── Check existing position ────────────────────────────────────
        if symbol in self.risk.open_positions:
            pos = self.risk.open_positions[symbol]
            # Check if SL/TP was already hit by the exchange
            result = self._position_state(symbol)
            if result.status == PositionStatus.UNKNOWN:
                log.warning(f"{symbol}: exchange state unavailable; leaving position untouched")
                return
            if result.status == PositionStatus.CLOSED:
                self._record_close(symbol, pos, float(current["close"]))
                log.info(f"[cyan]{symbol} position closed by exchange[/cyan]")
                return
            if self._pending_close_active(symbol):
                return

            # Signal flip → close manually
            if (pos.side == "long" and last["signal"] == -1) or \
               (pos.side == "short" and last["signal"] == 1):
                if symbol not in self.pending_closes and \
                        self.broker.close_position(symbol, pos.side, pos.size):
                    self.pending_closes[symbol] = {
                        "submitted_at": datetime.now(timezone.utc).isoformat(),
                    }
                    self._save_state()
                    log.info(f"[cyan]{symbol} signal-flip close submitted; awaiting confirmation[/cyan]")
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
                        self._save_state()   # persist updated SL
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
            self.pending_entries[symbol] = {
                "order_id": str(order["id"]), "side": side, "entry": float(entry_est),
                "sl": float(sl), "tp": float(tp), "size": float(size),
                "submitted_at": datetime.now(timezone.utc).isoformat(),
            }
            self._save_state()
            log.info(f"{symbol}: entry order accepted; awaiting exchange fill confirmation")


def run_live(testnet: bool = True):
    trader = LiveTrader(testnet=testnet)
    trader.run()
