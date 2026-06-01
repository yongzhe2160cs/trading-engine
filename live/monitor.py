"""
Health monitor for the live trading loop.

Runs as a separate lightweight process (or one-shot) and answers three
questions every cycle:

  1. Is the live loop still running?      → a heartbeat file exists
  2. When did it last beat?               → heartbeat age < threshold
  3. Do our positions match the exchange? → local state vs Bybit positions

Any failed check raises an alert: a timestamped line is appended to
``logs/monitor_alerts.log`` AND printed to stdout (and pushed via the notifier
if Telegram is configured). The monitor never trades and never mutates state —
it only observes and shouts.

Usage:
    python -m live.monitor --once                 # single check, exit code 0/1
    python -m live.monitor --interval 60          # poll every 60s
    python -m live.monitor --interval 60 --no-broker   # heartbeat-only (no auth)
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from config.settings import SYMBOLS, POLL_INTERVAL_SEC, LOG_DIR, TESTNET
from live.heartbeat import read_heartbeat, heartbeat_age_seconds
from live.state import load_state
from live.reconcile import _exchange_side, _exchange_size, _query_position, _size_mismatch
from utils.logger import get_logger
from utils.notifier import notify as _default_notify

log = get_logger("monitor")

ALERT_LOG = LOG_DIR / "monitor_alerts.log"

# How stale a heartbeat may be before we consider the loop dead. The loop beats
# once per tick (POLL_INTERVAL_SEC), so allow a few missed beats for jitter,
# slow data fetches and clock skew before crying wolf.
DEFAULT_MAX_HEARTBEAT_AGE = max(180, POLL_INTERVAL_SEC * 3 + 30)


@dataclass
class HealthCheck:
    """Outcome of one health check.

    Attributes:
        name: Check identifier (e.g. ``"loop_running"``).
        ok: True if the check passed.
        detail: Human-readable explanation, shown in logs and alerts.
    """

    name: str
    ok: bool
    detail: str = ""

    def __str__(self) -> str:
        flag = "OK " if self.ok else "FAIL"
        return f"[{flag}] {self.name}: {self.detail}"


class HealthMonitor:
    """Observe-only health monitor for the live (EMA-cross) trading loop.

    Runs alongside the loop and, each cycle, verifies the loop is alive (fresh
    heartbeat) and that local position state matches the exchange. It never
    trades or mutates state — failures are logged, appended to the alert file,
    and pushed via the notifier. The clock, broker, and notifier are injectable
    for testing.
    """

    def __init__(
        self,
        broker=None,
        symbols=SYMBOLS,
        max_heartbeat_age: float | None = None,
        alert_log: Path | None = None,
        notify=_default_notify,
    ):
        """Configure the monitor.

        Args:
            broker: Exchange broker for position reconciliation; None = skip
                exchange checks (heartbeat-only, no auth required).
            symbols: Symbols to reconcile against local state.
            max_heartbeat_age: Seconds before a stale heartbeat is an alert
                (defaults to a few missed beats for jitter tolerance).
            alert_log: Override path for the append-only alert log.
            notify: Notifier callable ``(message, level)``.
        """
        self.broker = broker
        self.symbols = list(symbols)
        self.max_heartbeat_age = (
            max_heartbeat_age if max_heartbeat_age is not None else DEFAULT_MAX_HEARTBEAT_AGE
        )
        self.alert_log = Path(alert_log) if alert_log is not None else ALERT_LOG
        self.notify = notify

    # ── individual checks ──────────────────────────────────────────────

    def check_loop_running(self, now_epoch: float | None = None) -> HealthCheck:
        """Check the heartbeat file exists and is fresh.

        Args:
            now_epoch: Override "now" (epoch seconds) for testing.

        Returns:
            A failing :class:`HealthCheck` if the heartbeat is missing,
            timestamp-less, or older than ``max_heartbeat_age``; else passing.
        """
        hb = read_heartbeat()
        if hb is None:
            return HealthCheck(
                "loop_running", False, "no heartbeat file — loop never started or never beat"
            )
        age = heartbeat_age_seconds(hb, now_epoch=now_epoch)
        if age is None:
            return HealthCheck("loop_running", False, "heartbeat present but has no timestamp")
        ts = hb.get("ts", "?")
        if age > self.max_heartbeat_age:
            return HealthCheck(
                "loop_running",
                False,
                f"heartbeat is {age:.0f}s old (last beat {ts}, limit {self.max_heartbeat_age:.0f}s) "
                f"— loop appears stalled or dead",
            )
        return HealthCheck("loop_running", True, f"last beat {age:.0f}s ago ({ts})")

    def check_positions_match(self) -> HealthCheck:
        """Reconcile locally-persisted positions against the exchange.

        Flags side/size mismatches, orphans (exchange holds, local flat), and
        stale local positions (local holds, exchange flat). Skipped (passing)
        when no broker is configured.

        Returns:
            A failing :class:`HealthCheck` listing every mismatch, or passing.
        """
        if self.broker is None:
            return HealthCheck("positions_match", True, "skipped (no broker — heartbeat-only mode)")

        local = load_state()  # symbol → Position
        symbols = set(self.symbols) | set(local.keys())
        mismatches: list[str] = []

        for sym in sorted(symbols):
            # ``_query_position`` distinguishes a genuinely flat book from an
            # unreadable exchange (API error → "unknown"). The lossy
            # ``get_position`` collapses an error to ``None``, which would be
            # mis-reported below as "exchange flat" — a false mismatch alert
            # claiming the position vanished when we simply couldn't read it.
            try:
                status, live = _query_position(self.broker, sym)
            except Exception as e:
                mismatches.append(f"{sym}: exchange query failed ({e})")
                continue
            if status == "unknown":
                mismatches.append(
                    f"{sym}: exchange state unreadable (API error) — could not verify"
                )
                continue
            stored = local.get(sym)

            if live is None and stored is None:
                continue
            if live is None and stored is not None:
                mismatches.append(f"{sym}: local holds {stored.side} {stored.size}, exchange flat")
                continue
            if live is not None and stored is None:
                mismatches.append(
                    f"{sym}: exchange holds {_exchange_side(live)} {_exchange_size(live)}, "
                    f"local flat (orphan)"
                )
                continue
            # both open
            if _exchange_side(live) != stored.side:
                mismatches.append(
                    f"{sym}: side differs (local {stored.side}, exchange {_exchange_side(live)})"
                )
            elif _size_mismatch(_exchange_size(live), stored.size):
                mismatches.append(
                    f"{sym}: size differs (local {stored.size}, exchange {_exchange_size(live)})"
                )

        if mismatches:
            return HealthCheck("positions_match", False, "; ".join(mismatches))
        return HealthCheck("positions_match", True, "local state matches exchange")

    # ── orchestration ──────────────────────────────────────────────────

    def check(self, now_epoch: float | None = None) -> list[HealthCheck]:
        """Run every check once and return their results.

        Args:
            now_epoch: Override "now" (epoch seconds) for testing.

        Returns:
            The list of :class:`HealthCheck` results for this cycle.
        """
        return [
            self.check_loop_running(now_epoch=now_epoch),
            self.check_positions_match(),
        ]

    def _alert(self, message: str, level: str = "warning") -> None:
        """Timestamped alert → stdout + append-only file (+ notifier)."""
        ts = datetime.now(timezone.utc).isoformat()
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

    def run_once(self, now_epoch: float | None = None) -> bool:
        """Run all checks. Alert on each failure. Return True if all healthy."""
        checks = self.check(now_epoch=now_epoch)
        healthy = True
        for c in checks:
            if c.ok:
                log.info(f"[green]{c}[/green]")
            else:
                healthy = False
                self._alert(f"{c.name}: {c.detail}", level="critical")
        return healthy

    def run(self, interval: float = None, now_fn=None) -> None:
        """Poll the checks forever, sleeping ``interval`` seconds between cycles.

        Args:
            interval: Seconds between checks (defaults to POLL_INTERVAL_SEC).
            now_fn: Optional clock callable returning epoch seconds, for testing.

        Stops cleanly on KeyboardInterrupt.
        """
        interval = interval if interval is not None else float(POLL_INTERVAL_SEC)
        log.info(
            f"HealthMonitor started | interval={interval:.0f}s | "
            f"max_heartbeat_age={self.max_heartbeat_age:.0f}s | "
            f"broker={'on' if self.broker else 'off'}"
        )
        try:
            while True:
                now_epoch = now_fn() if now_fn else None
                self.run_once(now_epoch=now_epoch)
                time.sleep(interval)
        except KeyboardInterrupt:
            log.info("HealthMonitor stopped")


def _build_broker(testnet: bool):
    from execution.broker import Broker

    return Broker(testnet=testnet)


def main(argv=None) -> int:
    """CLI entry point. Returns 0 if healthy (``--once``) or on clean exit, 1 otherwise."""
    ap = argparse.ArgumentParser(description="Live trading loop health monitor")
    ap.add_argument(
        "--interval",
        type=float,
        default=None,
        help="seconds between checks (default: POLL_INTERVAL_SEC)",
    )
    ap.add_argument("--once", action="store_true", help="run a single check and exit")
    ap.add_argument(
        "--max-age", type=float, default=None, help="max heartbeat age in seconds before alerting"
    )
    ap.add_argument(
        "--no-broker",
        action="store_true",
        help="skip exchange position checks (heartbeat-only, no auth)",
    )
    ap.add_argument(
        "--mainnet", action="store_true", help="use mainnet broker (default follows TESTNET env)"
    )
    args = ap.parse_args(argv)

    broker = None
    if not args.no_broker:
        testnet = TESTNET and not args.mainnet
        try:
            broker = _build_broker(testnet=testnet)
        except Exception as e:
            log.warning(f"could not init broker ({e}) — falling back to heartbeat-only")

    mon = HealthMonitor(broker=broker, max_heartbeat_age=args.max_age)
    if args.once:
        return 0 if mon.run_once() else 1
    mon.run(interval=args.interval)
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
