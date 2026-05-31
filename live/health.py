"""
Startup / runtime health checks for the live trading process.

Where :mod:`live.preflight` answers *"is the **account** safe to trade?"* (keys,
balance, no stuck positions, sane risk limits), :class:`HealthChecker` answers
*"is the **host process** healthy enough to run?"* — the infrastructure layer
underneath trading:

  * disk space — log files and the SQLite metrics DB grow; a full disk silently
    breaks state persistence, the heartbeat and logging.
  * data/log dirs writable — state, heartbeat and metrics all assume they can
    write under ``DATA_DIR`` / ``LOG_DIR``.
  * state-file integrity — a half-written / corrupt ``live_state.json`` would be
    silently dropped (the loader starts fresh), orphaning live positions.
  * clock drift — Bybit rejects requests whose timestamp drifts too far from
    server time; signal/candle timing logic also assumes an accurate clock.
  * broker reachability — the exchange answers and returns a sane equity.
  * process memory — guard a long-running leak before the OOM killer does.

Run it once on startup (``assert_healthy`` — raises :class:`HealthCheckError` on
a critical failure so the process dies with a clear message) and optionally each
tick (``run`` — returns structured results to log / alert on). Every external
call has a failure path; nothing degrades silently.
"""

from __future__ import annotations

import json
import resource
import shutil
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from config.settings import DATA_DIR, LOG_DIR
from live.heartbeat import heartbeat_age_seconds, read_heartbeat
from live.resilience import InvalidResponseError, retry_call, validate_equity
from live.state import STATE_FILE
from utils.logger import get_logger

log = get_logger("health")

# Defaults — overridable via the constructor.
DEFAULT_MIN_FREE_MB = 200.0  # below this, refuse to start (logs/SQLite/state)
DEFAULT_MAX_CLOCK_DRIFT_S = 5.0  # Bybit recv_window is 5s by default
DEFAULT_MAX_RSS_MB = 2048.0  # process RSS ceiling (leak guard); warn-only


@dataclass
class HealthResult:
    """One health check's outcome. Mirrors preflight.CheckResult's shape."""

    name: str
    ok: bool
    detail: str = ""
    critical: bool = True

    def __str__(self) -> str:
        flag = "OK  " if self.ok else ("FAIL" if self.critical else "WARN")
        return f"[{flag}] {self.name}: {self.detail}"


class HealthCheckError(RuntimeError):
    """Raised by :meth:`HealthChecker.assert_healthy` when a critical check fails."""


def process_rss_mb() -> float | None:
    """Resident-set size of this process in MiB, or ``None`` if unavailable.

    ``ru_maxrss`` is reported in bytes on macOS but kilobytes on Linux — normalise
    both to MiB so the leak guard is portable."""
    try:
        ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    except Exception:  # pragma: no cover - platform dependent
        return None
    if ru <= 0:
        return None
    divisor = 1024 * 1024 if sys.platform == "darwin" else 1024
    return float(ru) / divisor


class HealthChecker:
    def __init__(
        self,
        broker=None,
        *,
        data_dir: Path = DATA_DIR,
        log_dir: Path = LOG_DIR,
        state_file: Path = STATE_FILE,
        min_free_mb: float = DEFAULT_MIN_FREE_MB,
        max_clock_drift_s: float = DEFAULT_MAX_CLOCK_DRIFT_S,
        max_rss_mb: float = DEFAULT_MAX_RSS_MB,
        max_heartbeat_age_s: float | None = None,
        now_fn: Callable[[], float] = time.time,
    ):
        """
        Args:
            broker: optional broker exposing ``get_equity`` and (for clock drift)
                ``server_time_ms``. When ``None``, the broker-dependent checks are
                reported as skipped (non-critical) so the host checks still run.
            data_dir / log_dir / state_file: locations to verify (injectable for
                tests).
            min_free_mb: critical floor for free disk on the data + log volumes.
            max_clock_drift_s: warn-or-fail threshold for |local − exchange| time.
            max_rss_mb: process RSS ceiling (warn-only leak guard).
            max_heartbeat_age_s: if set, the heartbeat check fails when the last
                beat is older than this. When ``None`` the heartbeat check is
                informational only (a fresh start has no heartbeat yet).
            now_fn: injectable wall-clock (seconds) for deterministic tests.
        """
        self.broker = broker
        self.data_dir = Path(data_dir)
        self.log_dir = Path(log_dir)
        self.state_file = Path(state_file)
        self.min_free_mb = float(min_free_mb)
        self.max_clock_drift_s = float(max_clock_drift_s)
        self.max_rss_mb = float(max_rss_mb)
        self.max_heartbeat_age_s = max_heartbeat_age_s
        self._now = now_fn

    # ── individual checks ──────────────────────────────────────────────

    def check_disk_space(self) -> HealthResult:
        """Free space on the data + log volumes must clear ``min_free_mb``."""
        worst: tuple[str, float] | None = None
        for label, path in (("data", self.data_dir), ("logs", self.log_dir)):
            try:
                # Walk up to the nearest existing parent (the dir may not exist yet).
                probe = path
                while not probe.exists() and probe != probe.parent:
                    probe = probe.parent
                free_mb = shutil.disk_usage(probe).free / (1024 * 1024)
            except Exception as e:
                return HealthResult("disk_space", False, f"could not stat {label} dir {path}: {e}")
            if worst is None or free_mb < worst[1]:
                worst = (label, free_mb)
        assert worst is not None
        label, free_mb = worst
        ok = free_mb >= self.min_free_mb
        return HealthResult(
            "disk_space",
            ok,
            (
                f"{free_mb:.0f} MB free on {label} volume (min {self.min_free_mb:.0f} MB)"
                if ok
                else f"only {free_mb:.0f} MB free on {label} volume "
                f"(< {self.min_free_mb:.0f} MB) — persistence/logging at risk"
            ),
        )

    def check_dirs_writable(self) -> HealthResult:
        """Data + log dirs must exist (creatable) and accept a write."""
        for label, path in (("data", self.data_dir), ("logs", self.log_dir)):
            try:
                path.mkdir(parents=True, exist_ok=True)
                probe = path / ".health_write_probe"
                probe.write_text("ok", encoding="utf-8")
                probe.unlink()
            except Exception as e:
                return HealthResult("dirs_writable", False, f"{label} dir {path} not writable: {e}")
        return HealthResult("dirs_writable", True, "data + log dirs writable")

    def check_state_integrity(self) -> HealthResult:
        """The persisted state file, if present, must be parseable JSON.

        A corrupt file is non-critical — the loader starts fresh and startup
        reconciliation adopts any orphan exchange position — but it means losing
        local SL/trail context, so surface it loudly."""
        p = self.state_file
        if not p.exists():
            return HealthResult("state_integrity", True, "no state file (fresh start)")
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except Exception as e:
            return HealthResult(
                "state_integrity",
                False,
                f"state file {p} is corrupt ({e}) — local position context will be lost",
                critical=False,
            )
        if not isinstance(raw, dict):
            return HealthResult(
                "state_integrity", False, f"state file {p} is not a JSON object", critical=False
            )
        n = len(raw.get("positions", {}) or {})
        return HealthResult("state_integrity", True, f"state file parses ({n} position(s))")

    def check_clock_drift(self) -> HealthResult:
        """|local clock − exchange server time| must stay under the threshold.

        Skipped (non-critical) when no broker / no ``server_time_ms`` is wired."""
        if self.broker is None or not hasattr(self.broker, "server_time_ms"):
            return HealthResult(
                "clock_drift", True, "skipped (no broker server-time source)", critical=False
            )
        try:
            server_ms = self.broker.server_time_ms()
        except Exception as e:
            return HealthResult(
                "clock_drift", False, f"could not read exchange server time: {e}", critical=False
            )
        if not server_ms:
            return HealthResult(
                "clock_drift", False, "exchange returned no server time", critical=False
            )
        drift = abs(self._now() - float(server_ms) / 1000.0)
        ok = drift <= self.max_clock_drift_s
        return HealthResult(
            "clock_drift",
            ok,
            (
                f"clock drift {drift:.2f}s (limit {self.max_clock_drift_s:.0f}s)"
                if ok
                else f"clock drift {drift:.2f}s exceeds {self.max_clock_drift_s:.0f}s — "
                f"sync NTP; exchange may reject timestamped requests"
            ),
        )

    def check_broker_reachable(self) -> HealthResult:
        """Exchange answers an equity query (retried) and returns a sane value.

        Skipped (non-critical) when no broker is wired (heartbeat-only callers)."""
        if self.broker is None:
            return HealthResult("broker_reachable", True, "skipped (no broker)", critical=False)
        try:
            equity = retry_call(
                self.broker.get_equity,
                attempts=3,
                base_delay=0.5,
                label="health.get_equity",
            )
        except Exception as e:
            return HealthResult(
                "broker_reachable", False, f"equity query failed after retries: {e}"
            )
        try:
            equity = validate_equity(equity)
        except InvalidResponseError as e:
            return HealthResult("broker_reachable", False, f"equity response invalid: {e}")
        return HealthResult(
            "broker_reachable", True, f"exchange reachable, equity={equity:.2f} USDT"
        )

    def check_memory(self) -> HealthResult:
        """Process RSS below the leak-guard ceiling (warn-only)."""
        rss = process_rss_mb()
        if rss is None:
            return HealthResult("memory", True, "RSS unavailable on this platform", critical=False)
        ok = rss <= self.max_rss_mb
        return HealthResult(
            "memory",
            ok,
            (
                f"RSS {rss:.0f} MB (ceiling {self.max_rss_mb:.0f} MB)"
                if ok
                else f"RSS {rss:.0f} MB exceeds {self.max_rss_mb:.0f} MB — possible leak"
            ),
            critical=False,
        )

    def check_heartbeat(self) -> HealthResult:
        """Liveness of the heartbeat file, when a max age is configured.

        Informational on a cold start (no heartbeat yet); only *fails* when
        ``max_heartbeat_age_s`` is set and the last beat is older than it."""
        hb = read_heartbeat()
        if hb is None:
            return HealthResult(
                "heartbeat", True, "no heartbeat yet (loop not started)", critical=False
            )
        age = heartbeat_age_seconds(hb, now_epoch=self._now())
        if age is None:
            return HealthResult("heartbeat", False, "heartbeat has no timestamp", critical=False)
        if self.max_heartbeat_age_s is None:
            return HealthResult("heartbeat", True, f"last beat {age:.0f}s ago", critical=False)
        ok = age <= self.max_heartbeat_age_s
        return HealthResult(
            "heartbeat",
            ok,
            (
                f"last beat {age:.0f}s ago (limit {self.max_heartbeat_age_s:.0f}s)"
                if ok
                else f"heartbeat {age:.0f}s old (> {self.max_heartbeat_age_s:.0f}s) — loop stalled"
            ),
            critical=False,
        )

    # ── orchestration ──────────────────────────────────────────────────

    def run(self) -> list[HealthResult]:
        """Run every check and return the results (no raising)."""
        return [
            self.check_disk_space(),
            self.check_dirs_writable(),
            self.check_state_integrity(),
            self.check_clock_drift(),
            self.check_broker_reachable(),
            self.check_memory(),
            self.check_heartbeat(),
        ]

    def assert_healthy(self) -> list[HealthResult]:
        """Run all checks, log each, and raise on any *critical* failure."""
        results = self.run()
        failed = [r for r in results if not r.ok and r.critical]

        log.info("[bold]── Health checks ──[/bold]")
        for r in results:
            if r.ok:
                log.info(f"[green]{r}[/green]")
            elif r.critical:
                log.error(f"[red]{r}[/red]")
            else:
                log.warning(f"[yellow]{r}[/yellow]")

        if failed:
            names = ", ".join(r.name for r in failed)
            raise HealthCheckError(
                f"Health checks FAILED ({len(failed)} critical: {names}) — refusing to start. "
                f"Fix the host environment and retry."
            )
        log.info("[green]Health checks passed.[/green]")
        return results


def log_health_summary(results: list[HealthResult]) -> None:
    """Append a one-line health summary to the alert log (used by the monitor)."""
    ts = datetime.now(timezone.utc).isoformat()
    bad = [r for r in results if not r.ok]
    status = "OK" if not bad else "DEGRADED: " + ", ".join(r.name for r in bad)
    log.info(f"[{ts}] health {status}")
