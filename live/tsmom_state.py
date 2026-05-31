"""
Cross-restart persistence for the TSMOM daily-rebalance daemon.

The daemon holds two kinds of durable state that must survive a crash or restart:

  * the **book** — the signed contracts the strategy intends to hold per symbol,
    so a restart knows its own target and can reconcile it against the exchange;
  * the **circuit-breaker snapshot** — the RiskManager's peak/daily references and
    halt flag, so the daily-loss / max-drawdown / manual-halt breakers are not
    silently reset to "all clear" every time the process bounces.

This is deliberately a *separate* file from ``live/state.py`` (the EMA-cross
``LiveTrader``'s ``live_state.json``): the two strategies run independently and
must never clobber each other's persisted state. Written atomically (temp file +
rename) so a crash mid-write can never leave a half-written file.

File location: ``data/cache/tsmom_state.json`` (override via ``TSMOM_STATE_FILE``).
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from config.settings import DATA_DIR
from utils.logger import get_logger

log = get_logger("tsmom_state")

TSMOM_STATE_FILE = Path(os.getenv("TSMOM_STATE_FILE", str(DATA_DIR / "tsmom_state.json")))


@dataclass
class TsmomBook:
    """The persisted live state of the TSMOM book.

    Attributes:
        positions: exchange-symbol -> signed contracts currently held (the target
            book after the last completed rebalance; negative = short).
        risk: durable circuit-breaker snapshot from ``RiskManager.snapshot()``.
        last_rebalance: ISO date (``YYYY-MM-DD``) of the last completed rebalance,
            or ``None`` if the daemon has never rebalanced. Used to fire at most
            once per UTC day even across restarts.
        equity: last observed account equity (informational).
        saved_at: ISO timestamp of the last write (set by :func:`save_book`).
    """

    positions: dict = field(default_factory=dict)
    risk: dict = field(default_factory=dict)
    last_rebalance: str | None = None
    equity: float = 0.0
    saved_at: str | None = None


def save_book(book: TsmomBook, path: Path | None = None) -> None:
    """Atomically serialise the TSMOM book + risk snapshot to JSON."""
    p = path or TSMOM_STATE_FILE
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = asdict(book)
        payload["saved_at"] = datetime.now(timezone.utc).isoformat()
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(p)  # atomic rename
        log.debug(f"TSMOM state saved: {len(book.positions)} symbols -> {p}")
    except Exception as e:  # persistence must never crash the trading loop
        log.error(f"save_book failed: {e}")


def load_book(path: Path | None = None) -> TsmomBook:
    """Load the persisted TSMOM book, or a fresh empty book if none/corrupt."""
    p = path or TSMOM_STATE_FILE
    if not p.exists():
        log.info("No TSMOM state file found — starting fresh")
        return TsmomBook()
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        book = TsmomBook(
            positions={k: float(v) for k, v in (raw.get("positions") or {}).items()},
            risk=raw.get("risk") or {},
            last_rebalance=raw.get("last_rebalance"),
            equity=float(raw.get("equity", 0.0) or 0.0),
            saved_at=raw.get("saved_at"),
        )
        log.info(
            f"Restored TSMOM book: {len(book.positions)} symbol(s), "
            f"last_rebalance={book.last_rebalance} (saved {book.saved_at})"
        )
        return book
    except Exception as e:
        log.error(f"load_book failed: {e} — starting fresh")
        return TsmomBook()


def clear_book(path: Path | None = None) -> None:
    """Delete the TSMOM state file (e.g. after a clean flat shutdown)."""
    p = path or TSMOM_STATE_FILE
    if p.exists():
        p.unlink()
        log.info("TSMOM state file cleared")
