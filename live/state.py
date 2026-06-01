"""
Position state persistence — save/restore RiskManager open positions to JSON.

Protects against data loss on crash/restart. Called after every state change
in LiveTrader so the file always reflects current in-memory position state.

File location: data/cache/live_state.json (configurable via STATE_FILE env var).
"""

from __future__ import annotations

import json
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


def save_state(
    risk: "RiskManager", pending_entries: dict | None = None, pending_closes: dict | None = None
) -> None:
    """Serialise positions, pending orders, and durable risk controls to JSON."""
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
            "equity": risk.equity,
            "risk": risk.snapshot(),
            "positions": positions_raw,
            "pending_entries": pending_entries or {},
            "pending_closes": pending_closes or {},
        }
        tmp = STATE_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(STATE_FILE)  # atomic rename
        log.debug(f"State saved: {len(positions_raw)} positions → {STATE_FILE}")
    except Exception as e:
        log.error(f"save_state failed: {e}")


def _quarantine(p: Path) -> None:
    """Move a corrupt state file aside (best-effort) so it is preserved for
    forensics and the next ``save_state`` cannot silently overwrite the evidence.
    """
    try:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        dest = p.with_name(f"{p.name}.corrupt-{stamp}")
        p.replace(dest)
        log.error(f"[red]Quarantined corrupt live state -> {dest}[/red]")
    except Exception as e:  # never let cleanup mask the original failure
        log.error(f"could not quarantine corrupt live state {p}: {e}")


def _fresh_snapshot() -> dict:
    return {"positions": {}, "risk": {}, "pending_entries": {}, "pending_closes": {}}


def _halted_snapshot() -> dict:
    """Fail-closed snapshot for a corrupt load: empty book, but a halted risk
    snapshot so ``RiskManager.restore_snapshot`` re-arms the halt rather than
    silently clearing it, and ``loaded_corrupt`` so the trader can surface it."""
    return {
        "positions": {},
        "risk": {"halted": True},
        "pending_entries": {},
        "pending_closes": {},
        "loaded_corrupt": True,
    }


def load_snapshot(path: Path | None = None) -> dict:
    """Load persisted positions, pending orders, and risk controls from JSON.

    An **absent** file is a legitimate fresh start. A file that **exists but
    cannot be parsed** is lost durable safety state — including the persisted
    circuit-breaker halt flag — so it fails *closed*: the corrupt file is
    quarantined and a halted snapshot is returned, forcing the trader to start
    HALTED rather than silently re-arming a tripped breaker and trading blind.
    """
    from risk.manager import Position

    p = path or STATE_FILE
    if not p.exists():
        log.info("No state file found — starting fresh")
        return _fresh_snapshot()

    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"state root is {type(raw).__name__}, expected object")
        risk = raw.get("risk")
        if risk is not None and not isinstance(risk, dict):
            raise ValueError(f"risk snapshot is {type(risk).__name__}, expected object")
        positions = {}
        for sym, d in (raw.get("positions") or {}).items():
            # Parse ISO entry_time back to datetime if present
            et = d.get("entry_time")
            if isinstance(et, str):
                try:
                    d["entry_time"] = datetime.fromisoformat(et)
                except ValueError:
                    d["entry_time"] = None
            positions[sym] = Position(**d)

        saved_at = raw.get("saved_at", "unknown")
        log.info(f"Restored {len(positions)} position(s) from state " f"(saved {saved_at})")
        return {
            "positions": positions,
            "risk": risk or {"equity": raw.get("equity")},
            "pending_entries": raw.get("pending_entries", {}),
            "pending_closes": raw.get("pending_closes", {}),
        }
    except Exception as e:
        log.error(
            f"[red]load_state: corrupt live state ({e}) — starting HALTED, "
            f"operator must verify positions and resume[/red]"
        )
        _quarantine(p)
        return _halted_snapshot()


def load_state(path: Path | None = None) -> dict[str, "Position"]:
    """Compatibility helper returning only restored positions."""
    return load_snapshot(path)["positions"]


def clear_state() -> None:
    """Delete the state file (call after clean shutdown with no open positions)."""
    if STATE_FILE.exists():
        STATE_FILE.unlink()
        log.info("State file cleared")
