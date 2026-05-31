"""
Liveness heartbeat for the trading loop.

The live trader writes a heartbeat file at the end of every tick (see
``LiveTrader._tick``). An out-of-process monitor (``live/monitor.py``) reads it
to decide whether the loop is still alive and healthy. The file is tiny JSON,
written atomically (tmp + rename) so a reader never sees a half-written file.

File location: ``data/cache/heartbeat.json`` (override via the HEARTBEAT_FILE
env var). Kept separate from ``live_state.json`` so a monitor can poll it
cheaply without touching position state.
"""
from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from config.settings import DATA_DIR
from utils.logger import get_logger

log = get_logger("heartbeat")

HEARTBEAT_FILE = Path(os.getenv("HEARTBEAT_FILE", str(DATA_DIR / "heartbeat.json")))


def write_heartbeat(status: dict | None = None, path: Path | None = None) -> None:
    """
    Write a heartbeat stamp. ``status`` is merged into the payload so callers can
    attach context (equity, open-position count, mode, …). Never raises — a
    failed heartbeat must not take down the trading loop.
    """
    p = path or HEARTBEAT_FILE
    now = datetime.now(timezone.utc)
    payload = {
        "ts":    now.isoformat(),
        "epoch": now.timestamp(),
        "pid":   os.getpid(),
    }
    if status:
        payload.update(status)

    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(p)   # atomic rename
    except Exception as e:   # pragma: no cover - defensive
        log.error(f"write_heartbeat failed: {e}")


def read_heartbeat(path: Path | None = None) -> dict | None:
    """Return the parsed heartbeat payload, or None if missing/corrupt."""
    p = path or HEARTBEAT_FILE
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception as e:
        log.warning(f"read_heartbeat failed: {e}")
        return None


def heartbeat_age_seconds(hb: dict | None, now_epoch: float | None = None) -> float | None:
    """
    Seconds elapsed since the heartbeat was written, or None if the payload has
    no usable timestamp. ``now_epoch`` is injectable for deterministic tests.
    """
    if not hb:
        return None
    ts = hb.get("epoch")
    if ts is None:
        iso = hb.get("ts")
        if not iso:
            return None
        try:
            ts = datetime.fromisoformat(iso).timestamp()
        except ValueError:
            return None
    now = now_epoch if now_epoch is not None else time.time()
    return max(0.0, now - float(ts))


def clear_heartbeat(path: Path | None = None) -> None:
    """Remove the heartbeat file (used on clean shutdown and in tests)."""
    p = path or HEARTBEAT_FILE
    if p.exists():
        p.unlink()
