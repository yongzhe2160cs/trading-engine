"""
Position reconciliation — make local state agree with the exchange.

The exchange is the single source of truth for what we actually hold. Local
state (``risk.open_positions``, persisted to ``live_state.json``) can drift from
reality whenever the bot is offline: a stop-loss fills, the position is closed
manually, or an order the bot placed just before a crash actually executed.

``reconcile`` walks every tradeable symbol and resolves each discrepancy by
*trusting the exchange*:

  * exchange flat, local open  → drop the stale local position
  * exchange open, local flat  → adopt the exchange position ("orphan")
  * exchange open, local open, but side/size differ → overwrite local from exchange

Adopted/overwritten positions inherit the exchange's stop-loss/take-profit when
Bybit reports them (it does, since the bot attaches SL/TP to the entry order);
when they're absent the position is adopted with no managed stop and flagged so
the operator knows trailing is disabled until a stop is re-established.

Used on startup by ``LiveTrader`` and on demand by ``live/monitor.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from execution.broker import PositionStatus
from risk.manager import Position, RiskManager
from live.state import save_state
from utils.logger import get_logger
from utils.notifier import notify as _default_notify
from utils.obs_log import log_event

log = get_logger("reconcile")

# Component tag for the structured startup-reconcile events emitted below
# (see utils.obs_log + GET /api/logs?component=reconcile).
_OBS = "reconcile"

# Relative tolerance when comparing local vs exchange position size.
_SIZE_RTOL = 1e-3


def _query_position(broker, sym):
    """Return ``(status, live_dict)`` where status is ``"open" | "flat" |
    "unknown"``.

    Prefer the broker's explicit ``get_position_state`` because it distinguishes
    a genuinely flat book from an *API error* (``PositionStatus.UNKNOWN``). The
    older ``get_position`` collapses both to ``None`` — and reconcile MUST NOT
    treat "couldn't read the exchange" as "exchange is flat", or a transient API
    error would clear a real open position from local state and the bot would
    stop managing (SL/TP/trailing) a live position. Falls back to the legacy
    ``get_position`` for brokers/mocks that don't implement the explicit API."""
    state_fn = getattr(broker, "get_position_state", None)
    if state_fn is not None:
        try:
            st = state_fn(sym)
        except Exception as e:  # treat an exception like an UNKNOWN read
            log.error(f"get_position_state {sym} raised: {e}")
            return "unknown", None
        if getattr(st, "status", None) == PositionStatus.UNKNOWN:
            return "unknown", None
        if getattr(st, "status", None) == PositionStatus.OPEN:
            return "open", st.position
        return "flat", None
    # Legacy brokers/mocks: only the lossy get_position is available.
    live = broker.get_position(sym)
    return ("open", live) if live is not None else ("flat", None)


@dataclass
class ReconcileAction:
    symbol: str
    action: str  # "ok" | "clear_stale" | "adopt_orphan" | "update_mismatch"
    detail: str = ""


@dataclass
class ReconcileReport:
    actions: list = field(default_factory=list)

    @property
    def changed(self) -> bool:
        return any(a.action != "ok" for a in self.actions)

    @property
    def adopted(self) -> list:
        return [a for a in self.actions if a.action == "adopt_orphan"]

    def summary(self) -> str:
        if not self.changed:
            return "reconcile: local state already matches exchange"
        parts = [f"{a.symbol}:{a.action}" for a in self.actions if a.action != "ok"]
        return "reconcile: " + ", ".join(parts)


def _exchange_side(live: dict) -> str:
    """Normalise a ccxt position dict's side to 'long' / 'short'."""
    side = (live.get("side") or "").lower()
    if side in ("long", "buy"):
        return "long"
    if side in ("short", "sell"):
        return "short"
    # Fall back to sign of contracts if side is absent
    contracts = float(live.get("contracts") or 0)
    return "long" if contracts >= 0 else "short"


def _exchange_size(live: dict) -> float:
    return abs(float(live.get("contracts") or 0))


def _exchange_price(live: dict, key: str, *info_keys: str) -> float | None:
    """Pull a price from the unified field, falling back to raw ``info`` keys."""
    val = live.get(key)
    if val in (None, "", 0, "0"):
        info = live.get("info") or {}
        for ik in info_keys:
            v = info.get(ik)
            if v not in (None, "", 0, "0"):
                val = v
                break
    if val in (None, "", 0, "0"):
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def position_from_exchange(symbol: str, live: dict) -> Position:
    """
    Build a ``Position`` from a ccxt position dict. Best-effort: entry and size
    are authoritative; SL/TP are used when the exchange reports them, else the
    position is adopted with sl_dist=0 (trailing-stop logic is a no-op until a
    real stop is set).
    """
    side = _exchange_side(live)
    size = _exchange_size(live)
    entry = _exchange_price(live, "entryPrice", "avgPrice", "entryPrice") or 0.0
    sl = _exchange_price(live, "stopLossPrice", "stopLoss")
    tp = _exchange_price(live, "takeProfitPrice", "takeProfit")

    sl_dist = abs(entry - sl) if (sl and entry) else 0.0
    return Position(
        symbol=symbol,
        side=side,
        entry=entry,
        sl=sl if sl is not None else 0.0,
        tp=tp if tp is not None else 0.0,
        size=size,
        entry_time=None,  # unknown — exchange does not expose our entry time
        sl_dist=sl_dist,
        best_price=entry,
        be_triggered=False,
    )


def _size_mismatch(a: float, b: float) -> bool:
    return abs(a - b) > max(1e-8, _SIZE_RTOL * max(abs(a), abs(b)))


def reconcile(
    risk: RiskManager,
    broker,
    symbols,
    persist: bool = True,
    notify=_default_notify,
) -> ReconcileReport:
    """
    Reconcile ``risk.open_positions`` against live exchange positions for every
    symbol in ``symbols``. Mutates ``risk`` in place and (by default) persists
    the result. Returns a ``ReconcileReport`` of the actions taken.
    """
    report = ReconcileReport()

    for sym in list(symbols):
        status, live = _query_position(broker, sym)
        stored = risk.open_positions.get(sym)

        # ── exchange state unreadable (API error) → never assume flat ──
        # Leave local state exactly as-is and flag it; clearing or adopting on
        # an UNKNOWN read would corrupt our view of a live position.
        if status == "unknown":
            held = f"{stored.side} {stored.size}" if stored is not None else "flat"
            msg = f"{sym}: exchange state unavailable — keeping local state ({held})"
            log.warning(f"[yellow]{msg}[/yellow]")
            report.actions.append(ReconcileAction(sym, "unknown", msg))
            if notify and stored is not None:
                notify(
                    f"⚠️ {sym}: could not read exchange position — keeping local "
                    f"state ({held}); reconcile skipped",
                    level="warning",
                )
            continue

        # ── both flat ──────────────────────────────────────────────
        if live is None and stored is None:
            continue

        # ── exchange flat, local thinks it holds → stale ───────────
        if live is None and stored is not None:
            risk.close_position(sym)
            msg = (
                f"{sym}: local state had {stored.side} {stored.size} but exchange "
                f"is flat — cleared stale position"
            )
            log.warning(f"[yellow]{msg}[/yellow]")
            report.actions.append(ReconcileAction(sym, "clear_stale", msg))
            continue

        # ── exchange open, local flat → orphan, adopt it ──────────
        if live is not None and stored is None:
            pos = position_from_exchange(sym, live)
            risk.register_position(pos)
            no_stop = (
                " (NO stop-loss reported — trailing disabled until set)" if pos.sl_dist == 0 else ""
            )
            msg = (
                f"{sym}: orphan position on exchange ({pos.side} {pos.size} @ "
                f"{pos.entry:.4f}) — adopted into local state{no_stop}"
            )
            log.warning(f"[red]{msg}[/red]")
            report.actions.append(ReconcileAction(sym, "adopt_orphan", msg))
            if notify:
                notify(
                    f"⚠️ Adopted orphan position: {sym} {pos.side} {pos.size} @ "
                    f"{pos.entry:.4f}{no_stop}",
                    level="warning",
                )
            continue

        # ── both open → check for side / size mismatch ─────────────
        live_side = _exchange_side(live)
        live_size = _exchange_size(live)

        if live_side != stored.side:
            # Direction flipped underneath us — replace wholesale from exchange.
            pos = position_from_exchange(sym, live)
            risk.register_position(pos)
            msg = (
                f"{sym}: side mismatch (local {stored.side}, exchange {live_side}) "
                f"— replaced local from exchange"
            )
            log.warning(f"[red]{msg}[/red]")
            report.actions.append(ReconcileAction(sym, "update_mismatch", msg))
            if notify:
                notify(
                    f"⚠️ Position side mismatch {sym}: local {stored.side} vs "
                    f"exchange {live_side} — trusting exchange",
                    level="warning",
                )
            continue

        if _size_mismatch(live_size, stored.size):
            old_size = stored.size
            stored.size = live_size
            new_entry = _exchange_price(live, "entryPrice", "avgPrice")
            if new_entry:
                stored.entry = new_entry
            msg = (
                f"{sym}: size mismatch (local {old_size}, exchange {live_size}) "
                f"— updated local size to match exchange"
            )
            log.warning(f"[yellow]{msg}[/yellow]")
            report.actions.append(ReconcileAction(sym, "update_mismatch", msg))
            continue

        report.actions.append(ReconcileAction(sym, "ok", f"{sym}: in sync"))

    # Structured audit trail of how startup state diverged from the exchange.
    # One event per resolved divergence (the common in-sync "ok" actions are
    # no-ops and skipped), plus a summary so /api/logs shows the whole reconcile
    # at a glance. Adoptions and mismatches are the high-signal ones (a live
    # position we did not know about, or one that changed underneath us), so
    # they ride at error level; stale-clears and unreadable reads at warning.
    diverged = [a for a in report.actions if a.action != "ok"]
    for a in diverged:
        level = "error" if a.action in ("adopt_orphan", "update_mismatch") else "warning"
        log_event(
            _OBS, "reconcile_action", level=level, symbol=a.symbol, action=a.action, detail=a.detail
        )
    log_event(
        _OBS,
        "reconcile_summary",
        level="warning" if diverged else "info",
        total_actions=len(report.actions),
        n_diverged=len(diverged),
        n_adopted=len(report.adopted),
        changed=report.changed,
    )

    if persist and report.changed:
        save_state(risk)

    return report
