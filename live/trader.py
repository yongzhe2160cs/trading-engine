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
    SYMBOLS,
    TIMEFRAME,
    STRATEGY,
    RISK,
    POLL_INTERVAL_SEC,
    ENTRY_ORDER_TTL_SEC,
    POST_ONLY,
    POST_ONLY_FALLBACK_BARS,
)
from config.validate import print_validation_report, ConfigError
from data.fetcher import fetch_ohlcv
from strategy.indicators import add_indicators
from strategy.signals import generate_signals
from risk.manager import RiskManager, Position
from execution.broker import Broker, PositionQuery, PositionStatus, PostOnlyExecutor
from live.state import save_state, load_snapshot, clear_state
from live.heartbeat import write_heartbeat, clear_heartbeat
from live.metrics import get_recorder, record_from_trader
from utils.notifier import notify, alert_circuit_breaker, alert_order_placed, alert_error
from live.alerter import get_alerter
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
    def __init__(
        self,
        symbols=SYMBOLS,
        timeframe=TIMEFRAME,
        testnet=True,
        broker=None,
        mode="live",
        post_only=POST_ONLY,
        post_only_fallback_bars=POST_ONLY_FALLBACK_BARS,
    ):
        self.symbols = symbols
        self.timeframe = timeframe
        self.mode = mode  # "live" | "paper" — surfaced in the heartbeat
        # broker is injectable for testing (mock); defaults to the live Bybit broker
        self.broker = broker if broker is not None else Broker(testnet=testnet)
        equity = self.broker.get_equity() or 10_000.0
        self.risk = RiskManager(equity=equity)
        self.alerter = get_alerter()
        self.metrics = get_recorder()
        # Post-only (maker) execution state machine — one per symbol. Disabled by
        # default; enable via POST_ONLY env var once fill rates are validated.
        self.post_only = post_only
        self._po_executors: dict[str, PostOnlyExecutor] = (
            {sym: PostOnlyExecutor(self.broker, post_only_fallback_bars) for sym in symbols}
            if post_only
            else {}
        )
        self.pending_entries: dict[str, dict] = {}
        self.pending_closes: dict[str, dict] = {}

        # Restore position state from previous run
        saved = load_snapshot()
        if saved.get("loaded_corrupt"):
            # load_snapshot already quarantined the bad file and returned a
            # halted snapshot; surface it loudly so the halt is attributed to
            # lost state, not a tripped breaker.
            log.error(
                "[red]Live state file was corrupt — quarantined and starting "
                "HALTED. Verify exchange positions before resuming.[/red]"
            )
        self.risk.restore_snapshot(saved.get("risk", {}))
        self.pending_entries = saved.get("pending_entries", {})
        self.pending_closes = saved.get("pending_closes", {})
        saved_positions = saved.get("positions", {})
        for sym, pos in saved_positions.items():
            if sym in self.symbols:
                self.risk.open_positions[sym] = pos
                log.info(
                    f"  Restored: {sym} {pos.side} @ {pos.entry:.4f} "
                    f"SL={pos.sl:.4f} BE={pos.be_triggered}"
                )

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
        orphan positions, fixes side/size drift). The health monitor performs the
        same checks independently via live.reconcile.
        """
        for sym in list(self.symbols):
            result = self._position_state(sym)
            stored = self.risk.open_positions.get(sym)

            if result.status == PositionStatus.UNKNOWN:
                log.warning(
                    f"[yellow]{sym}: exchange position state unavailable; "
                    f"preserving local state[/yellow]"
                )
                continue
            live_pos = result.position
            if result.status == PositionStatus.CLOSED and stored is not None:
                # Exchange has no position but we think we do — closed while offline
                log.warning(
                    f"[yellow]{sym}: state had open position but exchange shows none "
                    f"— clearing stale state[/yellow]"
                )
                self.risk.close_position(sym)
                self._save_state()

            elif result.status == PositionStatus.OPEN and stored is None:
                if sym in self.pending_entries:
                    self._confirm_pending(sym, live_pos)
                    continue
                # Exchange has a position but we have no record — orphan
                live_size = float(live_pos.get("contracts", 0) or 0)
                live_side = live_pos.get("side", "?")
                log.warning(
                    f"[red]{sym}: orphan position on exchange "
                    f"({live_side} {live_size}) — no entry/SL/trail data. "
                    f"Manual review required.[/red]"
                )
                notify(
                    f"⚠️ Orphan position detected: {sym} {live_side} {live_size}\n"
                    f"Bot has no entry/SL data. Close manually or accept unknown risk.",
                    level="critical",
                )
                self.risk._halted = True
                self._save_state()
        self._sync_pending_entries()

    def _save_state(self) -> None:
        save_state(self.risk, self.pending_entries, self.pending_closes)

    def _position_state(self, symbol: str) -> PositionQuery:
        """Use explicit broker states, with compatibility for simple test brokers."""
        if hasattr(self.broker, "get_position_state"):
            return self.broker.get_position_state(symbol)
        try:
            pos = self.broker.get_position(symbol)
            return (
                PositionQuery(PositionStatus.OPEN, pos)
                if pos
                else PositionQuery(PositionStatus.CLOSED)
            )
        except Exception as e:
            return PositionQuery(PositionStatus.UNKNOWN, error=str(e))

    def _confirm_pending(self, symbol: str, live_pos: dict) -> None:
        pending = self.pending_entries.pop(symbol)
        if hasattr(self.broker, "cancel_order"):
            # If the limit was partially filled, cancel the unfilled remainder
            # before promoting the live contracts into managed state.
            self.broker.cancel_order(symbol, pending["order_id"])
        entry = float(live_pos.get("entryPrice") or live_pos.get("average") or pending["entry"])
        size = float(live_pos.get("contracts") or live_pos.get("filled") or pending["size"])
        self.risk.register_position(
            Position(
                symbol=symbol,
                side=pending["side"],
                entry=entry,
                sl=float(pending["sl"]),
                tp=float(pending["tp"]),
                size=size,
                entry_time=datetime.now(timezone.utc),
                sl_dist=abs(entry - float(pending["sl"])),
                best_price=entry,
                be_triggered=False,
            )
        )
        self._save_state()
        alert_order_placed(
            symbol, pending["side"], size, entry, float(pending["sl"]), float(pending["tp"])
        )
        self.alerter.alert_position_opened(
            symbol, pending["side"], size, entry, float(pending["sl"]), float(pending["tp"])
        )
        log.info(f"[green]{symbol}: entry fill confirmed at {entry:.4f}[/green]")

    def _sync_pending_closes(self) -> None:
        """Age out stale pending close orders.

        Close orders placed via broker.close_position are tracked in
        pending_closes so _process_symbol doesn't re-submit them. The only
        normal exit is _record_close, which fires when the exchange reports
        PositionStatus.CLOSED. But if the market order is accepted by the
        exchange yet never settles (network split, silent rejection), the
        symbol stays in pending_closes forever and every subsequent
        signal-flip check is blocked.

        If the exchange still reports the position as OPEN after
        ENTRY_ORDER_TTL_SEC seconds, clear pending_closes so the next tick
        retries the close. Uses the same TTL as entry orders for symmetry.
        Closes #211
        """
        for symbol in list(self.pending_closes):
            submitted_raw = self.pending_closes[symbol].get("submitted_at", "")
            try:
                submitted = datetime.fromisoformat(submitted_raw)
            except (ValueError, TypeError):
                self.pending_closes.pop(symbol, None)
                self._save_state()
                continue
            age = (datetime.now(timezone.utc) - submitted).total_seconds()
            if age < ENTRY_ORDER_TTL_SEC:
                continue
            result = self._position_state(symbol)
            if result.status == PositionStatus.OPEN:
                log.warning(
                    f"[yellow]{symbol}: pending close is {age:.0f}s old but position "
                    f"still open — clearing to retry close[/yellow]"
                )
                self.pending_closes.pop(symbol, None)
                self._save_state()
            elif result.status == PositionStatus.CLOSED:
                # Position closed — let _process_symbol's normal path detect it
                # on the next tick; just drop the stale pending marker.
                self.pending_closes.pop(symbol, None)
                self._save_state()
            # UNKNOWN: leave pending, retry on next tick

    def _sync_pending_entries(self) -> None:
        """Promote accepted entries only after the exchange reports a real fill."""
        for symbol, pending in list(self.pending_entries.items()):
            result = self._position_state(symbol)
            if result.status == PositionStatus.OPEN:
                self._confirm_pending(symbol, result.position or {})
                continue
            if result.status == PositionStatus.UNKNOWN:
                continue
            order = (
                self.broker.fetch_order(pending["order_id"], symbol)
                if hasattr(self.broker, "fetch_order")
                else None
            )
            status = str((order or {}).get("status", "")).lower()
            if status in {"canceled", "cancelled", "rejected", "expired"}:
                log.warning(f"{symbol}: pending entry {pending['order_id']} ended as {status}")
                self.pending_entries.pop(symbol, None)
                self._save_state()
                continue
            if status in {"closed", "filled"}:
                log.error(f"{symbol}: entry filled but no live position is visible; halting")
                self.pending_entries.pop(symbol, None)
                self.risk._halted = True
                self._save_state()
                notify(
                    f"{symbol}: filled entry has no visible live position. Manual review required.",
                    level="critical",
                )
                continue
            submitted = datetime.fromisoformat(pending["submitted_at"])
            age = (datetime.now(timezone.utc) - submitted).total_seconds()
            if age >= ENTRY_ORDER_TTL_SEC and hasattr(self.broker, "cancel_order"):
                if self.broker.cancel_order(symbol, pending["order_id"]):
                    log.warning(f"{symbol}: cancelled stale unfilled entry {pending['order_id']}")
                    self.pending_entries.pop(symbol, None)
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
        clear_heartbeat()  # a stopped loop must not look alive to the monitor
        if not self.risk.open_positions:
            clear_state()

    def request_stop(self) -> None:
        global _running
        _running = False

    def _tick(self):
        now = datetime.now(timezone.utc)
        # Snapshot the day's P&L BEFORE update_equity resets the daily baseline.
        day_pnl_pct = self.risk.daily_pnl_pct
        day_pnl_abs = self.risk.equity - self.risk._daily_start

        # Update equity
        equity = self.broker.get_equity()
        if equity > 0:
            self.risk.update_equity(equity)
            self._save_state()

        log.info(
            f"Tick @ {now.isoformat()} | "
            f"equity={self.risk.equity:.2f} | dd={self.risk.drawdown:.2%}"
        )

        # Drawdown threshold alerts (5/10/15%) and the daily P&L summary.
        self.alerter.alert_drawdown(self.risk.drawdown)
        self.alerter.maybe_daily_summary(now, day_pnl_abs, day_pnl_pct, self.risk.equity)

        for sym in self.symbols:
            self._process_symbol(sym)

        # Heartbeat: stamp end-of-tick so the health monitor can detect a
        # stalled/dead loop. Written last so it only beats after a full tick.
        write_heartbeat(
            {
                "mode": self.mode,
                "equity": round(self.risk.equity, 2),
                "drawdown": round(self.risk.drawdown, 4),
                "open_positions": len(self.risk.open_positions),
                "symbols": list(self.symbols),
                "halted": self.risk._halted,
            }
        )

        # Record the equity/PnL/funding time-series. Best-effort: a metrics
        # failure must never take down the trading loop (same contract as the
        # heartbeat above).
        try:
            record_from_trader(self.metrics, self)
        except Exception as e:  # pragma: no cover - defensive
            log.warning(f"metrics record failed: {e}")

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
        notional = pos.entry * pos.size
        pnl_pct = pnl / notional if notional else 0.0
        self.risk.record_trade_result(pnl)
        self.risk.record_trade_pnl(symbol, pnl)
        self.risk.close_position(symbol)
        self.pending_closes.pop(symbol, None)
        self._save_state()
        self.alerter.alert_position_closed(symbol, pos.side, pnl, pnl_pct, reason="exchange/exit")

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

        last = df.iloc[-2]  # last CLOSED candle
        current = df.iloc[-1]
        self._sync_pending_entries()
        self._sync_pending_closes()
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

            # Signal flip → close manually
            if (pos.side == "long" and last["signal"] == -1) or (
                pos.side == "short" and last["signal"] == 1
            ):
                if symbol not in self.pending_closes and self.broker.close_position(
                    symbol, pos.side, pos.size
                ):
                    self.pending_closes[symbol] = {
                        "submitted_at": datetime.now(timezone.utc).isoformat(),
                    }
                    self._save_state()
                    log.info(
                        f"[cyan]{symbol} signal-flip close submitted; awaiting confirmation[/cyan]"
                    )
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
                        log.info(
                            f"[yellow]{symbol} trailing SL: {pos.sl:.4f} → {new_sl:.4f} "
                            f"(BE={pos.be_triggered})[/yellow]"
                        )
                        pos.sl = new_sl
                        self._save_state()  # persist updated SL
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

        side = "long" if sig_val == 1 else "short"
        # New signal alert (throttled per symbol+direction).
        adx_strength = last.get("adx")
        self.alerter.alert_signal(
            symbol,
            side,
            float(adx_strength) if adx_strength is not None and not pd.isna(adx_strength) else 0.0,
        )
        entry_est = current["open"]  # next candle open estimate
        sl = last["sl_price"]
        tp = last["tp_price"]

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
        if self.post_only and symbol in self._po_executors:
            # Post-only path: advance the per-symbol state machine; returns the
            # filled order (maker or market fallback) or None while still resting.
            order = self._po_executors[symbol].execute(
                symbol,
                ccxt_side,
                size,
                sl,
                tp,
                limit_price=entry_est,
            )
        else:
            order = self.broker.place_order(
                symbol=symbol,
                side=ccxt_side,
                size=size,
                sl_price=sl,
                tp_price=tp,
                limit_price=entry_est,
            )
        if order:
            self.pending_entries[symbol] = {
                "order_id": str(order["id"]),
                "side": side,
                "entry": float(entry_est),
                "sl": float(sl),
                "tp": float(tp),
                "size": float(size),
                "submitted_at": datetime.now(timezone.utc).isoformat(),
            }
            self._save_state()
            log.info(f"{symbol}: entry order accepted; awaiting exchange fill confirmation")


def run_live(testnet: bool = True, preflight: bool = True, health: bool = True):
    """
    Build the live Bybit broker, run host **health** checks then the **account**
    pre-flight checklist (unless disabled), and start the trading loop.

    A failed health check raises HealthCheckError and a failed pre-flight raises
    PreflightError — either way the loop never starts. Health runs first because a
    full disk / unwritable state dir / skewed clock would make a passing
    pre-flight meaningless.
    """
    broker = Broker(testnet=testnet)
    if health:
        from live.health import HealthChecker

        HealthChecker(broker).assert_healthy()
    if preflight:
        from live.preflight import assert_preflight

        assert_preflight(broker)
    trader = LiveTrader(testnet=testnet, broker=broker)
    trader.run()
