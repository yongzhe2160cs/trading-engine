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
import math
import os
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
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
        loaded_corrupt: transient (never persisted) flag set by :func:`load_book`
            when the on-disk state existed but could not be parsed/validated. The
            returned book then carries a halted risk snapshot so the daemon starts
            HALTED instead of silently resuming with breaker state lost.
    """

    positions: dict = field(default_factory=dict)
    risk: dict = field(default_factory=dict)
    last_rebalance: str | None = None
    equity: float = 0.0
    saved_at: str | None = None
    loaded_corrupt: bool = False


def save_book(book: TsmomBook, path: Path | None = None) -> None:
    """Atomically serialise the TSMOM book + risk snapshot to JSON."""
    p = path or TSMOM_STATE_FILE
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = asdict(book)
        payload.pop("loaded_corrupt", None)  # transient — never persisted
        payload["saved_at"] = datetime.now(timezone.utc).isoformat()
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(p)  # atomic rename
        log.debug(f"TSMOM state saved: {len(book.positions)} symbols -> {p}")
    except Exception as e:  # persistence must never crash the trading loop
        log.error(f"save_book failed: {e}")


def _quarantine(p: Path) -> None:
    """Move a corrupt state file aside (best-effort) so it is preserved for
    forensics and the next ``save_book`` cannot silently overwrite the evidence.
    """
    try:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        dest = p.with_name(f"{p.name}.corrupt-{stamp}")
        p.replace(dest)
        log.error(f"[red]Quarantined corrupt TSMOM state -> {dest}[/red]")
    except Exception as e:  # never let cleanup mask the original failure
        log.error(f"could not quarantine corrupt TSMOM state {p}: {e}")


def _parse_book(raw: object) -> TsmomBook:
    """Build a validated :class:`TsmomBook` from a decoded payload.

    Raises ``ValueError`` if the payload is structurally wrong or carries an
    insane value (non-finite contracts/equity, malformed rebalance date). JSON
    admits ``NaN``/``Infinity`` tokens, so a syntactically valid file can still
    decode to numbers that would poison rebalance sizing — those are rejected
    here and treated as corruption by the caller, not loaded into the book.
    """
    if not isinstance(raw, dict):
        raise ValueError(f"state root is {type(raw).__name__}, expected object")

    positions: dict[str, float] = {}
    for k, v in (raw.get("positions") or {}).items():
        contracts = float(v)
        if not math.isfinite(contracts):
            raise ValueError(f"position {k!r} is non-finite: {v!r}")
        positions[str(k)] = contracts

    equity = float(raw.get("equity", 0.0) or 0.0)
    if not math.isfinite(equity) or equity < 0:
        raise ValueError(f"equity is non-finite/negative: {equity!r}")

    last_rebalance = raw.get("last_rebalance")
    if last_rebalance is not None:
        date.fromisoformat(str(last_rebalance))  # raises ValueError if malformed

    risk = raw.get("risk")
    if risk is not None and not isinstance(risk, dict):
        raise ValueError(f"risk snapshot is {type(risk).__name__}, expected object")

    return TsmomBook(
        positions=positions,
        risk=risk or {},
        last_rebalance=last_rebalance,
        equity=equity,
        saved_at=raw.get("saved_at"),
    )


def load_book(path: Path | None = None) -> TsmomBook:
    """Load the persisted TSMOM book; fail *safe* on corruption.

    An **absent** file is a legitimate fresh start → empty book. A file that
    **exists but cannot be parsed/validated** is data loss of durable safety
    state (the book *and* the circuit-breaker snapshot, including a tripped halt
    flag). Silently returning a fresh "all-clear" book there would re-arm a
    halted breaker and trade blind — the exact failure this daemon's persistence
    exists to prevent. So corruption is handled distinctly: the bad file is
    quarantined and the returned book carries ``loaded_corrupt=True`` plus a
    ``{"halted": True}`` risk snapshot, forcing the daemon to start HALTED and
    require an explicit operator resume.
    """
    p = path or TSMOM_STATE_FILE
    if not p.exists():
        log.info("No TSMOM state file found — starting fresh")
        return TsmomBook()
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        book = _parse_book(raw)
        log.info(
            f"Restored TSMOM book: {len(book.positions)} symbol(s), "
            f"last_rebalance={book.last_rebalance} (saved {book.saved_at})"
        )
        return book
    except Exception as e:
        log.error(
            f"[red]load_book: corrupt TSMOM state ({e}) — starting HALTED, "
            f"operator must verify positions and resume[/red]"
        )
        _quarantine(p)
        # Fail closed: a halted snapshot the daemon will restore, so a lost
        # state file cannot silently reset the breakers to "all clear".
        return TsmomBook(loaded_corrupt=True, risk={"halted": True})


def clear_book(path: Path | None = None) -> None:
    """Delete the TSMOM state file (e.g. after a clean flat shutdown)."""
    p = path or TSMOM_STATE_FILE
    if p.exists():
        p.unlink()
        log.info("TSMOM state file cleared")
