"""
Position state persistence — save/restore RiskManager open positions to JSON.

Protects against data loss on crash/restart. Called after every state change
in LiveTrader so the file always reflects current in-memory position state.

File location: data/cache/live_state.json (configurable via STATE_FILE env var).
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

from config.settings import DATA_DIR
from utils.logger import get_logger

if TYPE_CHECKING:
    from risk.manager import RiskManager, Position

log = get_logger("state")

STATE_FILE = Path(os.getenv("STATE_FILE", str(DATA_DIR / "live_state.json")))


def _parse_journal_timestamp(symbol: str, journal: dict, key: str) -> None:
    value = journal.get(key)
    if not isinstance(value, str):
        raise ValueError(f"{symbol}: pending journal {key} must be an ISO timestamp")
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        raise ValueError(f"{symbol}: pending journal {key} must include a timezone")


def _validate_pending_journals(pending_entries: dict, pending_closes: dict) -> None:
    for symbol, journal in pending_entries.items():
        if not isinstance(journal, dict):
            raise ValueError(f"{symbol}: pending entry journal must be a mapping")
        _parse_journal_timestamp(symbol, journal, "submitted_at")
        if journal.get("cancel_requested_at") is not None:
            _parse_journal_timestamp(symbol, journal, "cancel_requested_at")
        if not isinstance(journal.get("order_id"), str) or not journal["order_id"]:
            raise ValueError(f"{symbol}: pending entry order_id must be a non-empty string")
        if journal.get("side") not in {"long", "short"}:
            raise ValueError(f"{symbol}: pending entry side is invalid")
        values = tuple(journal.get(field) for field in ("entry", "sl", "tp", "size"))
        if not all(isinstance(value, (int, float)) and not isinstance(value, bool)
                   and math.isfinite(value) and value > 0 for value in values):
            raise ValueError(f"{symbol}: pending entry prices and size must be finite and positive")
        entry, sl, tp, _ = values
        if not ((journal["side"] == "long" and sl < entry < tp)
                or (journal["side"] == "short" and tp < entry < sl)):
            raise ValueError(f"{symbol}: pending entry stop and target are invalid")
    for symbol, journal in pending_closes.items():
        if not isinstance(journal, dict):
            raise ValueError(f"{symbol}: pending close journal must be a mapping")
        _parse_journal_timestamp(symbol, journal, "submitted_at")


def _empty_snapshot(load_error: str | None = None) -> dict:
    snapshot = {"positions": {}, "risk": {}, "pending_entries": {}, "pending_closes": {}}
    if load_error is not None:
        snapshot["load_error"] = load_error
    return snapshot


def save_state(risk: "RiskManager", pending_entries: dict | None = None,
               pending_closes: dict | None = None) -> bool:
    """Serialise positions, pending orders, and durable risk controls to JSON."""
    tmp = STATE_FILE.with_suffix(".tmp")
    try:
        STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        positions_raw = {}
        for sym, pos in risk.open_positions.items():
            d = asdict(pos)
            # entry_time may be a datetime — convert to ISO string
            if hasattr(d.get("entry_time"), "isoformat"):
                d["entry_time"] = d["entry_time"].isoformat()
            positions_raw[sym] = d

        payload = {
            "saved_at": datetime.now(timezone.utc).isoformat(),
            "equity":   risk.equity,
            "risk": risk.snapshot(),
            "positions": positions_raw,
            "pending_entries": pending_entries or {},
            "pending_closes": pending_closes or {},
        }
        with tmp.open("w", encoding="utf-8") as target:
            json.dump(payload, target, indent=2, allow_nan=False)
            target.flush()
            os.fsync(target.fileno())
        tmp.replace(STATE_FILE)   # atomic rename
        dir_fd = os.open(STATE_FILE.parent, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
        log.debug(f"State saved: {len(positions_raw)} positions → {STATE_FILE}")
        return True
    except Exception as e:
        log.error(f"save_state failed: {e}")
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        return False


def load_snapshot(path: Path | None = None) -> dict:
    """
    Load persisted positions, pending orders, and risk controls from JSON.
    """
    from risk.manager import Position

    p = path or STATE_FILE
    if not p.exists():
        log.info("No state file found — starting fresh")
        return _empty_snapshot()

    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("state snapshot must be a mapping")
        positions_raw = raw.get("positions", {})
        pending_entries = raw.get("pending_entries", {})
        pending_closes = raw.get("pending_closes", {})
        if not isinstance(positions_raw, dict):
            raise ValueError("positions snapshot must be a mapping")
        if not isinstance(pending_entries, dict):
            raise ValueError("pending_entries snapshot must be a mapping")
        if not isinstance(pending_closes, dict):
            raise ValueError("pending_closes snapshot must be a mapping")
        _validate_pending_journals(pending_entries, pending_closes)
        positions = {}
        for sym, d in positions_raw.items():
            if not isinstance(d, dict):
                raise ValueError(f"{sym}: position snapshot must be a mapping")
            # Parse ISO entry_time back to datetime if present
            et = d.get("entry_time")
            if isinstance(et, str):
                d["entry_time"] = datetime.fromisoformat(et)
            position = Position(**d)
            if position.symbol != sym:
                raise ValueError(f"{sym}: embedded position symbol {position.symbol!r} does not match")
            if position.side not in {"long", "short"}:
                raise ValueError(f"{sym}: invalid position side {position.side!r}")
            if not isinstance(position.be_triggered, bool):
                raise ValueError(f"{sym}: invalid position be_triggered {position.be_triggered!r}")
            if position.entry_time is not None and (
                    not isinstance(position.entry_time, datetime)
                    or position.entry_time.tzinfo is None):
                raise ValueError(f"{sym}: invalid position entry_time {position.entry_time!r}")
            for field in ("entry", "sl", "tp", "size"):
                value = getattr(position, field)
                if not isinstance(value, (int, float)) or isinstance(value, bool) \
                        or not math.isfinite(value) or value <= 0:
                    raise ValueError(f"{sym}: invalid position {field} {value!r}")
            for field in ("sl_dist", "best_price"):
                value = getattr(position, field)
                if not isinstance(value, (int, float)) or isinstance(value, bool) \
                        or not math.isfinite(value) or value < 0:
                    raise ValueError(f"{sym}: invalid position {field} {value!r}")
            positions[sym] = position

        saved_at = raw.get("saved_at", "unknown")
        log.info(f"Restored {len(positions)} position(s) from state "
                 f"(saved {saved_at})")
        return {
            "positions": positions,
            "risk": raw.get("risk", {"equity": raw.get("equity")}),
            "pending_entries": pending_entries,
            "pending_closes": pending_closes,
        }
    except Exception as e:
        log.error(f"load_state failed: {e} — returning flagged empty snapshot")
        return _empty_snapshot(str(e))


def load_state(path: Path | None = None) -> dict[str, "Position"]:
    """Compatibility helper returning only restored positions."""
    return load_snapshot(path)["positions"]


def clear_state() -> None:
    """Delete the state file (call after clean shutdown with no open positions)."""
    if STATE_FILE.exists():
        STATE_FILE.unlink()
        log.info("State file cleared")
