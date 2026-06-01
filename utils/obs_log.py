"""Structured JSON event logging for critical decision paths.

The Rich logger in :mod:`utils.logger` is for *humans* reading a console; this
module is for *machines* (and operators after the fact) auditing **why** the
live engine did what it did. Every call to :func:`log_event` appends one JSON
object — ``{ts, epoch, level, component, event, ...fields}`` — to a rotating
JSONL file (``logs/events.jsonl`` by default) and forwards a compact line to the
standard logging system.

Why a file (not just in-memory)? The TSMOM daemon and the FastAPI dashboard run
in **separate processes**, exactly like ``live/alerter.py``'s SQLite history.
A shared append-only file is the simplest medium that lets ``GET /api/logs``
surface what the daemon just decided without a database dependency.

The store is self-trimming: once the file exceeds ``OBS_LOG_MAX_LINES`` lines it
is rewritten keeping only the most-recent half, so it can never grow unbounded
on a long-running box.

Design notes:
  * **stdlib only** — no new dependencies on the live-money path.
  * **clock injectable** — :func:`log_event` takes ``clock`` so tests are
    deterministic and never touch the wall clock.
  * **never raises** — an observability call must not be able to crash a trade
    decision; any I/O error is swallowed (and mirrored to the human logger).

Usage::

    from utils.obs_log import log_event
    log_event("tsmom_daemon", "rebalance_start", equity=10123.4, n_targets=3)
    log_event("tsmom_daemon", "flatten", level="warning", reason="circuit_breaker")
"""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

from utils.logger import get_logger

_log = get_logger("obs_log")

# Process-wide lock so concurrent threads (daemon poll + API) never interleave a
# partial JSON line into the file.
_LOCK = threading.Lock()

# Levels we accept, mapped to the human logger method used for the mirror line.
_LEVELS = ("debug", "info", "warning", "error", "critical")

# Default trim ceiling; overridable via env for tiny test files.
_DEFAULT_MAX_LINES = 5000

Clock = Callable[[], datetime]


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def event_log_path() -> Path:
    """Resolve the JSONL event-log path.

    ``OBS_LOG_FILE`` wins; otherwise ``<repo>/logs/events.jsonl``. The repo root
    is this file's grandparent (``utils/obs_log.py`` → repo). Resolved lazily on
    every call so tests can point it at a tmp dir via the env var.
    """
    env = os.environ.get("OBS_LOG_FILE")
    if env:
        return Path(env)
    repo_root = Path(__file__).resolve().parent.parent
    return repo_root / "logs" / "events.jsonl"


def _max_lines() -> int:
    try:
        return max(100, int(os.environ.get("OBS_LOG_MAX_LINES", _DEFAULT_MAX_LINES)))
    except (TypeError, ValueError):
        return _DEFAULT_MAX_LINES


def _coerce_level(level: str) -> str:
    level = str(level).lower().strip()
    return level if level in _LEVELS else "info"


def _trim_if_needed(path: Path, max_lines: int) -> None:
    """Rewrite ``path`` keeping the most-recent half once it exceeds ``max_lines``.

    Caller holds ``_LOCK``. Best-effort: on any error we leave the file as-is —
    an oversized log is better than a lost or truncated one.
    """
    try:
        with path.open("r", encoding="utf-8") as fh:
            lines = fh.readlines()
        if len(lines) <= max_lines:
            return
        keep = lines[-(max_lines // 2) :]
        tmp = path.with_suffix(path.suffix + ".tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            fh.writelines(keep)
        os.replace(tmp, path)
    except OSError as e:  # pragma: no cover - defensive
        _log.warning(f"obs_log trim failed: {e}")


def log_event(
    component: str,
    event: str,
    level: str = "info",
    *,
    clock: Optional[Clock] = None,
    **fields,
) -> dict:
    """Record one structured event and return the dict that was written.

    ``component`` is the subsystem (``"tsmom_daemon"``, ``"api"``, ...), ``event``
    is a short stable verb-phrase key (``"rebalance_start"``, ``"flatten"``), and
    ``**fields`` are JSON-serialisable decision inputs/outputs. Unknown levels
    fall back to ``"info"``. Never raises.
    """
    now = (clock or _utcnow)()
    level_name = _coerce_level(level)
    record = {
        "ts": now.isoformat(),
        "epoch": now.timestamp(),
        "level": level_name,
        "component": str(component),
        "event": str(event),
    }
    # Merge caller fields without letting them clobber the reserved keys.
    for k, v in fields.items():
        if k not in record:
            record[k] = v

    try:
        line = json.dumps(record, default=str, separators=(",", ":"))
    except (TypeError, ValueError) as e:  # pragma: no cover - default=str covers most
        _log.warning(f"obs_log serialisation failed for {event!r}: {e}")
        return record

    path = event_log_path()
    try:
        with _LOCK:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
            _trim_if_needed(path, _max_lines())
    except OSError as e:  # pragma: no cover - defensive: never crash a trade path
        _log.warning(f"obs_log write failed for {event!r}: {e}")

    # Mirror to the human logger so console/file operators see it too.
    getattr(_log, level_name, _log.info)(f"[{component}] {event} {fields}")
    return record


def read_events(
    limit: int = 100,
    *,
    component: Optional[str] = None,
    level: Optional[str] = None,
    event: Optional[str] = None,
) -> list[dict]:
    """Return up to ``limit`` recent events, newest first, with optional filters.

    Malformed lines (e.g. a partial write that lost the race despite the lock,
    or a hand-edited file) are skipped, not fatal. Returns ``[]`` when the log
    does not exist yet.
    """
    path = event_log_path()
    if not path.exists():
        return []
    limit = max(1, int(limit))
    try:
        with _LOCK:
            with path.open("r", encoding="utf-8") as fh:
                lines = fh.readlines()
    except OSError as e:  # pragma: no cover - defensive
        _log.warning(f"obs_log read failed: {e}")
        return []

    out: list[dict] = []
    for raw in reversed(lines):  # newest first
        raw = raw.strip()
        if not raw:
            continue
        try:
            rec = json.loads(raw)
        except (ValueError, TypeError):
            continue
        if component is not None and rec.get("component") != component:
            continue
        if level is not None and rec.get("level") != level:
            continue
        if event is not None and rec.get("event") != event:
            continue
        out.append(rec)
        if len(out) >= limit:
            break
    return out
