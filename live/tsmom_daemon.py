"""
Daily-rebalance daemon for the validated TSMOM book.

``TsmomTrader`` (live/tsmom_trader.py) is a one-shot command: given fresh OHLCV
and equity it diffs the live contracts against the vol-targeted TSMOM target and
(optionally) fires the market orders to close the gap. That is the right unit of
work, but on its own it has three gaps for unattended operation:

  1. **No loop** — something has to call ``rebalance()`` once per day, sleep until
     the next window, and survive restarts.
  2. **No persisted controls** — the RiskManager's drawdown/daily references and
     halt flag live only in memory, so a restart silently re-arms a tripped
     breaker.
  3. **No circuit breakers on the path** — the daily-loss / max-drawdown breakers
     and the manual kill-switch never gate the TSMOM rebalance.

``TsmomDaemon`` closes all three. It wraps a ``TsmomTrader``, owns a
``RiskManager`` and the persisted :class:`~live.tsmom_state.TsmomBook`, reconciles
that book against the exchange on startup, and runs the daily loop with every
rebalance gated behind the breakers and a kill-switch file. When a breaker trips
it flattens the book and stops trading until an operator resumes it.

Everything external (clock, sleep, broker, data source, notifier) is injectable so
the whole daemon is unit-testable with mocks and a fake clock.
"""

from __future__ import annotations

import os
import signal as _signal
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

from config.settings import DATA_DIR
from execution.broker import PositionStatus
from live.heartbeat import write_heartbeat
from live.tsmom_state import load_book, save_book
from live.tsmom_trader import DEPLOY, TsmomTrader
from risk.manager import RiskManager
from strategy.tsmom import TsmomParams
from utils.logger import get_logger
from utils.obs_log import log_event

log = get_logger("tsmom_daemon")

# Component tag for every structured event this daemon emits (see utils.obs_log
# and GET /api/logs). Keeping it a constant means the dashboard can filter the
# whole live-money decision trail with ?component=tsmom_daemon.
_OBS = "tsmom_daemon"

DEFAULT_KILL_SWITCH = Path(os.getenv("TSMOM_KILL_SWITCH", str(DATA_DIR / "tsmom.kill")))
DEFAULT_HEARTBEAT = Path(os.getenv("TSMOM_HEARTBEAT_FILE", str(DATA_DIR / "tsmom_heartbeat.json")))

# Contracts within this tolerance of each other are treated as equal (avoids
# churn / spurious reconcile mismatches from float noise).
_CONTRACT_TOL = 1e-6

# Post-execution fill check: a symbol whose live contracts differ from target by
# more than this is flagged as drift. Set above plan()'s 1e-4 no-trade threshold
# (and 4-decimal order rounding) so a leg intentionally left untraded — already
# within an order's worth of target — is not mistaken for an unfilled order.
_FILL_TOL = 1e-3


@dataclass
class ReconcileEntry:
    """One symbol's startup reconciliation outcome."""

    symbol: str
    persisted: float
    exchange: float
    action: str  # "ok" | "adopt_exchange" | "unknown"


def _signed_contracts(position: dict | None) -> float:
    """Signed contract count from a ccxt position dict (negative = short)."""
    if not position:
        return 0.0
    size = abs(float(position.get("contracts", 0) or 0))
    side = str(position.get("side", "")).lower()
    return -size if side in {"short", "sell"} else size


class TsmomDaemon:
    """A guarded, restartable daily-rebalance loop for the TSMOM book."""

    def __init__(
        self,
        broker,
        data_provider: Callable[[], dict],
        symbols: list[str],
        *,
        params: TsmomParams = DEPLOY,
        risk: RiskManager | None = None,
        execute: bool = False,
        sizing_mode: str = "equal",
        dynamic_risk: bool = False,
        risk_params=None,
        weight_window: int = 720,
        w_max: float = 0.6,
        turnover_lambda: float = 0.0,
        maker_first: bool = False,
        maker_attempts: int = 3,
        maker_wait_seconds: float = 10.0,
        maker_max_chase_bps: float | None = None,
        maker_adverse_drift_bps: float | None = None,
        rebalance_hour_utc: int = 0,
        kill_switch_path: str | Path | None = None,
        state_path: str | Path | None = None,
        heartbeat_path: str | Path | None = None,
        pre_trade_check: Callable[[dict], tuple[bool, str]] | None = None,
        notify: Callable[..., None] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        now_fn: Callable[[], datetime] | None = None,
        poll_seconds: int = 30,
        monitor_seconds: int = 300,
        install_signals: bool = True,
    ):
        """
        Args:
            broker: object exposing ``get_equity``, ``get_position_state`` and
                ``place_market_order`` / ``close_position`` (live Broker or mock).
            data_provider: zero-arg callable returning ``{data_symbol: DataFrame}``
                of fresh OHLCV for the strategy. Raise to signal stale/missing data
                (the loop catches it and retries).
            symbols: the data-symbols (e.g. ``"BTC_USDT_USDT"``) of the book; used
                for reconciliation and flattening.
            params: TSMOM parameters (defaults to the validated DEPLOY config).
            risk: a RiskManager (defaults to one seeded from current equity).
            execute: if False, plan only — never submit live orders (dry run).
            sizing_mode: portfolio weighting across the TSMOM sleeves —
                ``"equal"`` (default, 1/N), ``"mvo"`` (min-variance) or
                ``"risk-parity"`` (inverse-vol). Forwarded to ``TsmomTrader``.
            dynamic_risk: opt-in continuous gross-exposure scaler (vol-regime /
                drawdown / correlation overlays) applied to the *sizing*. This is
                distinct from — and composes with — the daemon's hard RiskManager
                breakers, which latch a full halt + flatten.
            risk_params: optional ``RiskParams`` for the ``dynamic_risk`` overlays
                (defaults to the three-overlay live config inside ``TsmomTrader``).
            weight_window / w_max / turnover_lambda: optimiser knobs forwarded to
                ``TsmomTrader`` for the non-equal sizing modes.
            maker_first: opt-in maker-first execution — rest each rebalance leg
                as a PostOnly limit (re-quoting the unfilled remainder up to
                ``maker_attempts`` times, ``maker_wait_seconds`` apart) and cross
                as a taker only for what is left. Captures the validated maker
                fee/spread saving; defaults off (plain market orders).
            maker_attempts / maker_wait_seconds: passive re-quote budget and the
                wait between attempts before the market fallback.
            rebalance_hour_utc: hour of day (UTC) to rebalance, 0-23.
            kill_switch_path: presence of this file halts + flattens the book.
            state_path / heartbeat_path: override persistence locations (tests).
            pre_trade_check: optional ``(data) -> (ok, reason)`` veto run before a
                rebalance (e.g. a deploy gate); a veto skips the day without
                flattening (the existing book is held).
            notify: ``(msg, level=...)`` alerter; defaults to a no-op.
            sleep_fn / now_fn: injectable clock for testing.
            poll_seconds: granularity of the responsive sleep between windows.
            monitor_seconds: how often, while sleeping between daily windows, to
                refresh equity and run the hard breakers (daily-loss / max-drawdown
                / kill-switch) so the daemon flattens *intra-day* on a breach
                instead of waiting up to a full day for the next rebalance. 0
                disables intra-day monitoring (breakers checked only at rebalance).
            install_signals: install SIGTERM/SIGINT handlers (skip in tests).
        """
        self.broker = broker
        self.data_provider = data_provider
        self.symbols = list(symbols)
        self.params = params
        self.execute = execute
        self.sizing_mode = sizing_mode
        self.dynamic_risk = dynamic_risk
        self.rebalance_hour_utc = int(rebalance_hour_utc)
        self.kill_switch_path = Path(kill_switch_path) if kill_switch_path else DEFAULT_KILL_SWITCH
        self.state_path = Path(state_path) if state_path else None
        self.heartbeat_path = Path(heartbeat_path) if heartbeat_path else DEFAULT_HEARTBEAT
        self.pre_trade_check = pre_trade_check
        self.notify = notify or (lambda *a, **k: None)
        self._sleep = sleep_fn
        self._now = now_fn or (lambda: datetime.now(timezone.utc))
        self.poll_seconds = max(1, int(poll_seconds))
        self.monitor_seconds = max(0, int(monitor_seconds))
        self._running = False

        equity = self._read_equity() or 10_000.0
        self.risk = risk if risk is not None else RiskManager(equity=equity)
        self.trader = TsmomTrader(
            broker,
            execute=execute,
            sizing_mode=sizing_mode,
            dynamic_risk=dynamic_risk,
            params=params,
            risk_params=risk_params,
            weight_window=weight_window,
            w_max=w_max,
            turnover_lambda=turnover_lambda,
            maker_first=maker_first,
            maker_attempts=maker_attempts,
            maker_wait_seconds=maker_wait_seconds,
            maker_max_chase_bps=maker_max_chase_bps,
            maker_adverse_drift_bps=maker_adverse_drift_bps,
        )

        # ── Cross-restart state: reload persisted book + breaker snapshot ──────
        self.book = load_book(self.state_path)
        if self.book.loaded_corrupt:
            # Corruption already forced a halted snapshot in load_book; surface
            # it loudly here so the halt is attributed to lost state, not a
            # tripped breaker, and reaches the alerter rather than just the log.
            self.notify(
                "🛑 TSMOM state file was corrupt — quarantined and started HALTED. "
                "Verify exchange positions before resuming.",
                level="critical",
            )
        if self.book.risk:
            self.risk.restore_snapshot(self.book.risk)
            if self.risk._halted:
                log.warning(
                    "[yellow]TSMOM restored in HALTED state — operator must resume[/yellow]"
                )

        # ── Startup reconciliation: persisted book vs actual exchange ─────────
        self.reconcile()

        if install_signals:
            self._install_signals()

        log.info(
            f"TsmomDaemon ready | execute={execute} | hour={self.rebalance_hour_utc:02d}:00 UTC "
            f"| symbols={self.symbols} | last_rebalance={self.book.last_rebalance}"
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _read_equity(self) -> float:
        try:
            return float(self.broker.get_equity() or 0.0)
        except Exception as e:
            log.error(f"get_equity failed: {e}")
            return 0.0

    def _exchange_symbols(self) -> list[str]:
        return [TsmomTrader._exchange_symbol(s) for s in self.symbols]

    def _persist(self) -> None:
        self.book.risk = self.risk.snapshot()
        self.book.equity = self.risk.equity
        save_book(self.book, self.state_path)

    def _install_signals(self) -> None:
        try:
            _signal.signal(_signal.SIGTERM, lambda *_: self.request_stop())
            _signal.signal(_signal.SIGINT, lambda *_: self.request_stop())
        except (ValueError, RuntimeError):
            # Not running in the main thread (e.g. under pytest) — skip silently.
            pass

    def _heartbeat(self, **extra) -> None:
        status = {
            "strategy": "tsmom",
            "execute": self.execute,
            "sizing_mode": self.sizing_mode,
            "dynamic_risk": self.dynamic_risk,
            "risk_scale": round(float(self.trader.last_risk_scale), 4),
            "equity": round(self.risk.equity, 2),
            "drawdown": round(self.risk.drawdown, 4),
            "halted": self.risk._halted,
            "maker_first": self.trader.maker_first,
            "last_fills": dict(self.trader.last_fills),
            "last_rebalance": self.book.last_rebalance,
            "open_symbols": [s for s, c in self.book.positions.items() if abs(c) > _CONTRACT_TOL],
        }
        status.update(extra)
        write_heartbeat(status, self.heartbeat_path)

    # ------------------------------------------------------------------
    # Startup reconciliation (task: resolve persisted vs exchange mismatch)
    # ------------------------------------------------------------------

    def reconcile(self) -> list[ReconcileEntry]:
        """Make the persisted book agree with the exchange before trading.

        The exchange is the source of truth. For every symbol we compare the
        persisted signed contracts against what Bybit actually reports; any
        mismatch is logged, alerted, and the book is overwritten from the
        exchange. A symbol whose state can't be read (API error) is left as-is and
        flagged ``unknown`` rather than wrongly assumed flat.
        """
        results: list[ReconcileEntry] = []
        changed = False
        for data_sym, ex_sym in zip(self.symbols, self._exchange_symbols()):
            state = self.broker.get_position_state(ex_sym)
            persisted = float(self.book.positions.get(ex_sym, 0.0))
            if state.status == PositionStatus.UNKNOWN:
                log.warning(
                    f"[yellow]{ex_sym}: exchange state unavailable — keeping persisted "
                    f"book ({persisted:+.4f})[/yellow]"
                )
                results.append(ReconcileEntry(ex_sym, persisted, float("nan"), "unknown"))
                continue
            exchange = _signed_contracts(state.position)
            if abs(exchange - persisted) > _CONTRACT_TOL:
                log.warning(
                    f"[red]{ex_sym}: book/exchange mismatch (persisted {persisted:+.4f}, "
                    f"exchange {exchange:+.4f}) — trusting exchange[/red]"
                )
                self.notify(
                    f"⚠️ TSMOM reconcile: {ex_sym} persisted {persisted:+.4f} vs "
                    f"exchange {exchange:+.4f} — adopted exchange",
                    level="warning",
                )
                self.book.positions[ex_sym] = exchange
                changed = True
                results.append(ReconcileEntry(ex_sym, persisted, exchange, "adopt_exchange"))
            else:
                results.append(ReconcileEntry(ex_sym, persisted, exchange, "ok"))
        if changed:
            self._persist()
        return results

    # ------------------------------------------------------------------
    # Circuit breakers (task: daily-loss, max-drawdown, kill-switch)
    # ------------------------------------------------------------------

    def kill_switch_active(self) -> bool:
        """True when the manual kill-switch file is present."""
        return self.kill_switch_path.exists()

    def breaker_check(self) -> tuple[bool, str]:
        """Refresh equity, then return ``(ok, reason)`` for the risk breakers.

        Order: manual kill-switch file first (an operator's explicit stop), then
        the RiskManager breakers (manual halt, daily-loss, max-drawdown, …). A
        tripped RiskManager breaker latches ``_halted`` so it stays halted until
        an explicit resume — exactly what we want for an unattended daemon.
        """
        equity = self._read_equity()
        if equity > 0:
            self.risk.update_equity(equity)
        if self.kill_switch_active():
            return False, f"kill-switch file present ({self.kill_switch_path})"
        return self.risk.can_trade()

    def _flatten(self, reason: str) -> None:
        """Close every open position (market, reduce-only) and zero the book."""
        log.warning(f"[red]TSMOM flatten triggered: {reason}[/red]")
        log_event(
            _OBS,
            "flatten",
            level="critical",
            reason=reason,
            execute=self.execute,
            symbols=self._exchange_symbols(),
        )
        for ex_sym in self._exchange_symbols():
            state = self.broker.get_position_state(ex_sym)
            if state.status == PositionStatus.UNKNOWN:
                log.error(f"{ex_sym}: cannot flatten — exchange state unavailable")
                continue
            signed = _signed_contracts(state.position)
            if abs(signed) <= _CONTRACT_TOL:
                self.book.positions[ex_sym] = 0.0
                continue
            side = "long" if signed > 0 else "short"
            if self.execute:
                ok = self.broker.close_position(ex_sym, side, abs(signed))
                if not ok:
                    log.error(f"{ex_sym}: flatten order failed")
                    continue
            self.book.positions[ex_sym] = 0.0
        self._persist()
        self.notify(f"🛑 TSMOM flattened — trading halted: {reason}", level="critical")

    # ------------------------------------------------------------------
    # One rebalance (the per-day unit of work)
    # ------------------------------------------------------------------

    def rebalance_once(self) -> dict:
        """Run exactly one guarded rebalance. Safe to call directly (cron-style).

        Returns a result dict: ``{"executed": bool, "reason": str, "orders": [...]}``.
        On a tripped breaker the book is flattened and no rebalance orders are
        produced.
        """
        now = self._now()
        today = now.date().isoformat()
        log_event(_OBS, "rebalance_start", date=today, execute=self.execute)

        ok, reason = self.breaker_check()
        if not ok:
            log.warning(f"TSMOM rebalance blocked ({reason}) — flattening")
            log_event(_OBS, "rebalance_blocked", level="warning", reason=reason)
            self._flatten(reason)
            self.book.last_rebalance = today
            self._persist()
            self._heartbeat(blocked=reason)
            return {"executed": False, "reason": reason, "orders": []}

        try:
            data = self.data_provider()
        except Exception as e:
            log.error(f"TSMOM data unavailable: {e} — skipping this window")
            log_event(_OBS, "data_unavailable", level="error", error=str(e))
            self.notify(f"TSMOM data unavailable: {e}", level="warning")
            self._heartbeat(blocked=f"data: {e}")
            return {"executed": False, "reason": f"data unavailable: {e}", "orders": []}

        if self.pre_trade_check is not None:
            gate_ok, gate_reason = self.pre_trade_check(data)
            if not gate_ok:
                log.warning(f"TSMOM pre-trade check vetoed rebalance: {gate_reason}")
                log_event(_OBS, "rebalance_vetoed", level="warning", reason=gate_reason)
                self.notify(f"TSMOM rebalance vetoed: {gate_reason}", level="warning")
                self.book.last_rebalance = today
                self._persist()
                self._heartbeat(blocked=f"gate: {gate_reason}")
                return {"executed": False, "reason": f"vetoed: {gate_reason}", "orders": []}

        equity = self.risk.equity
        orders = self.trader.rebalance(data, equity)
        target = self.trader.target_book(data, equity)
        # Persist the *full* target book (not just the changed legs) as the new
        # intended holding, so a restart reconciles against the correct target.
        self.book.positions = target
        self.book.last_rebalance = today
        self._persist()

        # Post-execution fill verification: confirm the exchange actually reached
        # the target. A rejected/partial fill (or an order that errored after some
        # legs went through) would otherwise sit undetected until the next restart
        # reconcile. We alert but do not mutate the persisted intended book.
        drift = self.verify_fills(target) if self.execute else []

        self._heartbeat(orders=len(orders), drift=len(drift))
        log.info(
            f"TSMOM rebalance {'EXECUTED' if self.execute else 'DRY RUN'}: "
            f"{len(orders)} order(s) @ equity {equity:.2f}"
        )
        log_event(
            _OBS,
            "rebalance_executed",
            equity=round(equity, 2),
            n_orders=len(orders),
            n_drift=len(drift),
            execute=self.execute,
            target=target,
        )
        if orders:
            self.notify(
                f"TSMOM rebalance: {len(orders)} order(s) "
                f"({'live' if self.execute else 'dry run'})",
                level="info",
            )
        return {
            "executed": self.execute,
            "reason": "",
            "orders": orders,
            "drift": drift,
        }

    def verify_fills(self, target: dict[str, float]) -> list[ReconcileEntry]:
        """Confirm the exchange book matches ``target`` after execution.

        Reads each symbol's live signed contracts and compares against the
        intended target. Any deviation beyond ``_FILL_TOL`` (a rejected order, a
        partial fill, or a leg that errored after earlier legs filled) is logged
        and alerted so an operator can intervene — the daemon's own startup
        reconcile would otherwise be the first thing to notice. Returns the list
        of drifting symbols (empty when every fill landed on target).

        Does not mutate the persisted book: that stays the *intended* target so a
        restart still reconciles toward where the strategy means to be.
        """
        drift: list[ReconcileEntry] = []
        for data_sym, ex_sym in zip(self.symbols, self._exchange_symbols()):
            want = float(target.get(ex_sym, 0.0))
            state = self.broker.get_position_state(ex_sym)
            if state.status == PositionStatus.UNKNOWN:
                log.warning(
                    f"[yellow]{ex_sym}: cannot verify fill — exchange state unavailable[/yellow]"
                )
                drift.append(ReconcileEntry(ex_sym, want, float("nan"), "unknown"))
                continue
            have = _signed_contracts(state.position)
            if abs(have - want) > _FILL_TOL:
                log.warning(
                    f"[red]{ex_sym}: fill drift — target {want:+.4f}, exchange {have:+.4f} "
                    f"(Δ {have - want:+.4f})[/red]"
                )
                self.notify(
                    f"⚠️ TSMOM fill drift: {ex_sym} target {want:+.4f} vs "
                    f"exchange {have:+.4f} — check for a rejected/partial order",
                    level="warning",
                )
                drift.append(ReconcileEntry(ex_sym, want, have, "drift"))
        return drift

    # ------------------------------------------------------------------
    # Daily loop
    # ------------------------------------------------------------------

    def seconds_until_next(self, now: datetime | None = None) -> float:
        """Seconds to wait until the next rebalance window.

        Returns 0.0 when a rebalance is due right now (the daily window has been
        reached and today's rebalance hasn't run yet — including a *missed* window
        after downtime). Otherwise the seconds until today's window (if still
        ahead and not done) or tomorrow's window (if today's is done/past).
        """
        now = now or self._now()
        target_today = now.replace(hour=self.rebalance_hour_utc, minute=0, second=0, microsecond=0)
        done_today = self.book.last_rebalance == now.date().isoformat()
        if done_today:
            next_fire = target_today + timedelta(days=1)
        elif now >= target_today:
            return 0.0
        else:
            next_fire = target_today
        return max(0.0, (next_fire - now).total_seconds())

    def _intraday_check(self) -> bool:
        """Mid-window safety poll: refresh equity, run the hard breakers, and
        flatten immediately if one trips.

        A daily-rebalance daemon otherwise evaluates the breakers only once per
        window, so a daily-loss / max-drawdown breach (or an operator dropping the
        kill-switch) mid-day would go unactioned for up to ~24h. This bounds the
        worst-case reaction time to ``monitor_seconds``. The RiskManager latches
        the halt, so the next rebalance window stays blocked until an operator
        resumes. Returns True when a breaker tripped.

        Idempotent across repeated trips: it only flattens (and alerts) while a
        position is still open, so once the book is flat a still-tripped breaker is
        a quiet no-op rather than an alert storm every interval.
        """
        ok, reason = self.breaker_check()
        if ok:
            return False
        holding = any(abs(c) > _CONTRACT_TOL for c in self.book.positions.values())
        if holding:
            log.warning(f"TSMOM intraday breaker tripped ({reason}) — flattening")
            self._flatten(reason)
        self._persist()
        self._heartbeat(blocked=reason, intraday=True)
        return True

    def request_stop(self) -> None:
        """Ask the loop to stop after the current step (signal-safe)."""
        log.warning("[yellow]TSMOM daemon stop requested[/yellow]")
        self._running = False

    def run(self) -> None:
        """Run the daily-rebalance loop until stopped.

        Sleeps in ``poll_seconds`` chunks so a stop signal is honoured promptly and
        a missed window (after downtime) fires as soon as the loop wakes. A
        rebalance that raises is logged and retried after a short backoff rather
        than killing the daemon.

        The heartbeat is refreshed on *every* poll chunk (not just once per
        window). Between daily rebalances the daemon can sleep for many hours; a
        single stale-on-entry beat would be indistinguishable from a dead or hung
        process to an external monitor, so beating each chunk keeps the liveness
        signal continuous and lets a monitor flag a genuinely stuck daemon.
        """
        self._running = True
        log.info("[bold]TsmomDaemon started[/bold]")
        while self._running:
            # Last-resort guard: no single iteration may kill the daemon. The
            # rebalance path has its own specific handler below; this outer guard
            # also covers the sleep / heartbeat / intraday-monitor path, which
            # would otherwise propagate an unexpected error (a heartbeat write
            # failure, a flatten that raises) straight out of run() and end all
            # supervision. Both paths throttle so a persistent fault can't
            # hot-loop. BaseException (KeyboardInterrupt/SystemExit) is *not*
            # caught, so a real shutdown signal still stops the loop.
            try:
                wait = self.seconds_until_next(self._now())
                if wait > 0:
                    slept = 0.0
                    since_monitor = 0.0
                    while slept < wait and self._running:
                        self._heartbeat(sleeping=True, wait_seconds=round(wait - slept))
                        chunk = min(float(self.poll_seconds), wait - slept)
                        self._sleep(chunk)
                        slept += chunk
                        since_monitor += chunk
                        if self.monitor_seconds and since_monitor >= self.monitor_seconds:
                            since_monitor = 0.0
                            if self._intraday_check():
                                break  # breaker tripped & flattened; refresh and re-loop
                    continue
                try:
                    self.rebalance_once()
                except Exception as e:
                    log.error(f"TSMOM rebalance error: {e}", exc_info=True)
                    self.notify(f"TSMOM rebalance error: {e}", level="critical")
                    # Throttle so a hard failure can't hot-loop the window.
                    self._sleep(self.poll_seconds)
            except Exception as e:
                log.error(f"TSMOM loop iteration error: {e}", exc_info=True)
                log_event(
                    _OBS,
                    "loop_iteration_error",
                    level="critical",
                    error=str(e),
                    error_type=type(e).__name__,
                )
                self.notify(f"TSMOM loop iteration error: {e}", level="critical")
                # Throttle so a persistent loop-path fault can't hot-loop.
                self._sleep(self.poll_seconds)
        log.info("[bold]TsmomDaemon stopped[/bold]")
        self._persist()
