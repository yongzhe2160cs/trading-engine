"""
Out-of-process health monitor for the TSMOM daily-rebalance daemon.

``live/monitor.py`` watches the EMA-cross ``LiveTrader`` loop — its heartbeat and
``live_state.json``. The TSMOM daemon (``live/tsmom_daemon.py``) runs entirely
independently, with its *own* heartbeat (``tsmom_heartbeat.json``) and persisted
book (``tsmom_state.json``), so the existing monitor is blind to it. This module
is the daemon's counterpart: a lightweight, read-only watcher that answers four
questions each cycle and shouts (stdout + append-only log + notifier) on any
failure:

  1. Is the daemon alive?        → heartbeat exists and is fresh (it now beats
                                    every poll-chunk, even while sleeping)
  2. Is it tradeable?            → not parked in a latched HALT
  3. Is it still rebalancing?    → ``last_rebalance`` within the staleness window
  4. Does the book match Bybit?  → persisted contracts vs exchange (broker mode)

It never trades and never mutates state — it only observes and alerts.

Usage:
    python -m live.tsmom_monitor --once                  # single check, exit 0/1
    python -m live.tsmom_monitor --interval 60           # poll every 60s
    python -m live.tsmom_monitor --once --no-broker      # heartbeat-only (no auth)
"""

from __future__ import annotations

import argparse
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from config.settings import DATA_DIR, LOG_DIR, TESTNET
from execution.broker import PositionStatus
from live.heartbeat import heartbeat_age_seconds, read_heartbeat
from live.monitor import HealthCheck
from live.tsmom_daemon import _CONTRACT_TOL, _signed_contracts
from live.tsmom_state import load_book
from utils.logger import get_logger
from utils.notifier import notify as _default_notify
from utils.obs_log import log_event

# Component tag for the structured daemon-health events (see utils.obs_log +
# GET /api/logs?component=tsmom_monitor).
_OBS = "tsmom_monitor"

log = get_logger("tsmom_monitor")

ALERT_LOG = LOG_DIR / "tsmom_monitor_alerts.log"

# Same defaults as the daemon so the monitor reads the files it actually writes.
DEFAULT_HEARTBEAT = Path(os.getenv("TSMOM_HEARTBEAT_FILE", str(DATA_DIR / "tsmom_heartbeat.json")))
DEFAULT_STATE = Path(os.getenv("TSMOM_STATE_FILE", str(DATA_DIR / "tsmom_state.json")))

# The daemon beats every ``poll_seconds`` (default 30s) even while sleeping, so a
# heartbeat older than several missed beats means the process is dead or hung.
DEFAULT_MAX_HEARTBEAT_AGE = 300.0
# A once-per-UTC-day strategy that hasn't rebalanced in this many days is stuck
# (stale data, a forever-vetoing gate, a wrong clock, …) and worth a shout.
DEFAULT_MAX_REBALANCE_AGE_DAYS = 2


class TsmomDaemonMonitor:
    """Read-only health checks for the TSMOM daemon's heartbeat + book."""

    def __init__(
        self,
        broker=None,
        *,
        heartbeat_path: str | Path | None = None,
        state_path: str | Path | None = None,
        max_heartbeat_age: float | None = None,
        max_rebalance_age_days: int | None = None,
        alert_log: Path | None = None,
        notify=_default_notify,
        now_fn=None,
    ):
        """Configure the daemon monitor.

        Args:
            broker: Broker for book reconciliation; None = heartbeat-only mode.
            heartbeat_path: Override the daemon heartbeat file to read.
            state_path: Override the persisted-book file to read.
            max_heartbeat_age: Seconds before a stale heartbeat alerts.
            max_rebalance_age_days: Days without a rebalance before alerting.
            alert_log: Override path for the append-only alert log.
            notify: Notifier callable ``(message, level)``.
            now_fn: Optional clock returning a tz-aware ``datetime``, for testing.
        """
        self.broker = broker
        self.heartbeat_path = Path(heartbeat_path) if heartbeat_path else DEFAULT_HEARTBEAT
        self.state_path = Path(state_path) if state_path else DEFAULT_STATE
        self.max_heartbeat_age = (
            max_heartbeat_age if max_heartbeat_age is not None else DEFAULT_MAX_HEARTBEAT_AGE
        )
        self.max_rebalance_age_days = (
            max_rebalance_age_days
            if max_rebalance_age_days is not None
            else DEFAULT_MAX_REBALANCE_AGE_DAYS
        )
        self.alert_log = Path(alert_log) if alert_log is not None else ALERT_LOG
        self.notify = notify
        self._now = now_fn or (lambda: datetime.now(timezone.utc))
        # Previous health verdict, so run_once emits a structured event only on a
        # *transition* — a 60s poll that re-logged the same degraded state every
        # cycle would flood /api/logs. None = no verdict observed yet.
        self._prev_healthy: bool | None = None

    # ── individual checks ──────────────────────────────────────────────

    def check_alive(self, hb: dict | None, now_epoch: float) -> HealthCheck:
        """Check the daemon heartbeat exists and is within ``max_heartbeat_age``.

        The daemon beats every poll-chunk (even while sleeping), so a heartbeat
        older than several missed beats means it's dead or hung.

        Args:
            hb: The parsed heartbeat dict (or None if the file is absent).
            now_epoch: Current time in epoch seconds.
        """
        if hb is None:
            return HealthCheck(
                "daemon_alive", False, "no heartbeat file — daemon never started or never beat"
            )
        age = heartbeat_age_seconds(hb, now_epoch=now_epoch)
        if age is None:
            return HealthCheck("daemon_alive", False, "heartbeat present but has no timestamp")
        ts = hb.get("ts", "?")
        if age > self.max_heartbeat_age:
            return HealthCheck(
                "daemon_alive",
                False,
                f"heartbeat is {age:.0f}s old (last beat {ts}, limit {self.max_heartbeat_age:.0f}s) "
                f"— daemon appears dead or hung",
            )
        return HealthCheck("daemon_alive", True, f"last beat {age:.0f}s ago ({ts})")

    def check_not_halted(self, hb: dict | None) -> HealthCheck:
        """Fail if the daemon is parked in a latched HALT (a breaker tripped).

        Args:
            hb: The parsed heartbeat dict (or None if absent → skipped/pass).
        """
        if hb is None:
            return HealthCheck("not_halted", True, "skipped (no heartbeat)")
        if hb.get("halted"):
            return HealthCheck(
                "not_halted",
                False,
                "daemon is HALTED (a circuit breaker tripped) — flat and parked until "
                "an operator resumes it",
            )
        return HealthCheck("not_halted", True, "breakers clear")

    def check_rebalance_fresh(self, hb: dict | None, now: datetime) -> HealthCheck:
        """Fail if the daemon hasn't rebalanced within ``max_rebalance_age_days``.

        A once-per-UTC-day strategy that hasn't rebalanced in days is stuck
        (stale data, a forever-vetoing gate, a wrong clock).

        Args:
            hb: The parsed heartbeat dict (its ``last_rebalance`` date is read).
            now: Current tz-aware time.
        """
        last = (hb or {}).get("last_rebalance")
        if not last:
            return HealthCheck("rebalance_fresh", True, "no rebalance yet (daemon just started)")
        try:
            last_date = datetime.strptime(last, "%Y-%m-%d").date()
        except (ValueError, TypeError):
            return HealthCheck("rebalance_fresh", False, f"unparseable last_rebalance {last!r}")
        age_days = (now.date() - last_date).days
        if age_days > self.max_rebalance_age_days:
            return HealthCheck(
                "rebalance_fresh",
                False,
                f"last rebalance was {last} ({age_days}d ago, limit "
                f"{self.max_rebalance_age_days}d) — daemon may be stuck",
            )
        return HealthCheck("rebalance_fresh", True, f"last rebalance {last} ({age_days}d ago)")

    def check_book_matches(self) -> HealthCheck:
        """Reconcile the persisted TSMOM book against exchange positions.

        Compares each persisted signed contract count to the exchange within
        ``_CONTRACT_TOL``; flags mismatches and unavailable/UNKNOWN states.
        Skipped (passing) when no broker is configured or the book is empty.
        """
        if self.broker is None:
            return HealthCheck("book_matches", True, "skipped (no broker — heartbeat-only mode)")
        book = load_book(self.state_path)
        if not book.positions:
            return HealthCheck("book_matches", True, "empty book — nothing to reconcile")

        mismatches: list[str] = []
        for ex_sym, persisted in sorted(book.positions.items()):
            try:
                state = self.broker.get_position_state(ex_sym)
            except Exception as e:
                mismatches.append(f"{ex_sym}: exchange query failed ({e})")
                continue
            if state.status == PositionStatus.UNKNOWN:
                mismatches.append(f"{ex_sym}: exchange state unavailable")
                continue
            exchange = _signed_contracts(state.position)
            if abs(exchange - float(persisted)) > _CONTRACT_TOL:
                mismatches.append(
                    f"{ex_sym}: book {float(persisted):+.4f} vs exchange {exchange:+.4f}"
                )

        if mismatches:
            return HealthCheck("book_matches", False, "; ".join(mismatches))
        return HealthCheck("book_matches", True, "persisted book matches exchange")

    # ── orchestration ──────────────────────────────────────────────────

    def check(self) -> list[HealthCheck]:
        """Run all four checks once and return their results."""
        now = self._now()
        hb = read_heartbeat(self.heartbeat_path)
        return [
            self.check_alive(hb, now.timestamp()),
            self.check_not_halted(hb),
            self.check_rebalance_fresh(hb, now),
            self.check_book_matches(),
        ]

    def _alert(self, message: str, level: str = "warning") -> None:
        """Timestamped alert → stdout + append-only file (+ notifier)."""
        ts = self._now().isoformat()
        line = f"[{ts}] [{level.upper()}] {message}"
        print(line, flush=True)
        try:
            self.alert_log.parent.mkdir(parents=True, exist_ok=True)
            with self.alert_log.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        except Exception as e:  # pragma: no cover - defensive
            log.error(f"failed to write alert log: {e}")
        if self.notify:
            self.notify(message, level=level)

    def run_once(self) -> bool:
        """Run all checks. Alert on each failure. Return True if all healthy."""
        healthy = True
        failed: list[dict] = []
        for c in self.check():
            if c.ok:
                log.info(f"[green]{c}[/green]")
            else:
                healthy = False
                failed.append({"name": c.name, "detail": c.detail})
                self._alert(f"{c.name}: {c.detail}", level="critical")

        # Emit a structured event only when the verdict changes, so a persistent
        # degraded state logs once (with the failing checks) rather than every
        # poll. The notifier/alerter still fire each cycle via _alert above.
        if healthy != self._prev_healthy:
            if healthy:
                # Skip a spurious "recovered" on the very first healthy poll.
                if self._prev_healthy is not None:
                    log_event(_OBS, "health_recovered", level="warning")
            else:
                log_event(_OBS, "health_degraded", level="critical", failed=failed)
            self._prev_healthy = healthy
        return healthy

    def run(self, interval: float = 60.0) -> None:
        """Poll the checks forever, sleeping ``interval`` seconds between cycles.

        Stops cleanly on KeyboardInterrupt.
        """
        log.info(
            f"TsmomDaemonMonitor started | interval={interval:.0f}s | "
            f"max_heartbeat_age={self.max_heartbeat_age:.0f}s | "
            f"max_rebalance_age={self.max_rebalance_age_days}d | "
            f"broker={'on' if self.broker else 'off'}"
        )
        try:
            while True:
                self.run_once()
                time.sleep(interval)
        except KeyboardInterrupt:
            log.info("TsmomDaemonMonitor stopped")


def _build_broker(testnet: bool):
    from execution.broker import Broker

    return Broker(testnet=testnet)


def main(argv=None) -> int:
    """CLI entry point. Returns 0 if healthy (``--once``) or on clean exit, 1 otherwise."""
    ap = argparse.ArgumentParser(description="TSMOM daily-rebalance daemon health monitor")
    ap.add_argument("--interval", type=float, default=60.0, help="seconds between checks")
    ap.add_argument("--once", action="store_true", help="run a single check and exit")
    ap.add_argument(
        "--max-age", type=float, default=None, help="max heartbeat age in seconds before alerting"
    )
    ap.add_argument(
        "--max-rebalance-age-days",
        type=int,
        default=None,
        help="alert if no rebalance within this many days",
    )
    ap.add_argument(
        "--no-broker",
        action="store_true",
        help="skip exchange book reconcile (heartbeat-only, no auth)",
    )
    ap.add_argument(
        "--mainnet", action="store_true", help="reconcile against mainnet (default testnet)"
    )
    args = ap.parse_args(argv)

    broker = None if args.no_broker else _build_broker(testnet=not args.mainnet and TESTNET)
    monitor = TsmomDaemonMonitor(
        broker=broker,
        max_heartbeat_age=args.max_age,
        max_rebalance_age_days=args.max_rebalance_age_days,
    )

    if args.once:
        return 0 if monitor.run_once() else 1
    monitor.run(interval=args.interval)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
