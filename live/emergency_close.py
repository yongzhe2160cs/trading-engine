"""
Emergency position close — the kill switch.

Market-closes every open position immediately and cancels any resting orders,
then clears local position state. Trusts the *exchange* for what is open (not
local state) so it still works after a crash that left state stale.

Closes positions for the configured universe plus any symbol found in local
state, so nothing the bot could have opened is missed.

Usage:
    python -m live.emergency_close            # asks for confirmation
    python -m live.emergency_close --yes      # no prompt (for scripts / cron)
    python -m live.emergency_close --mainnet  # mainnet (default follows TESTNET)
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

from config.settings import SYMBOLS, TESTNET
from live.reconcile import _exchange_side, _exchange_size, _query_position
from live.state import load_state, save_state
from risk.manager import RiskManager
from utils.logger import get_logger
from utils.notifier import notify as _default_notify
from utils.obs_log import log_event

log = get_logger("emergency_close")

# Component tag for the structured kill-all events emitted below
# (see utils.obs_log + GET /api/logs?component=emergency_close).
_OBS = "emergency_close"


@dataclass
class CloseResult:
    symbol: str
    attempted: bool
    closed: bool
    side: str = ""
    size: float = 0.0
    detail: str = ""
    # The exchange position state could not be read (API error). The kill switch
    # must NOT treat this as flat — it is surfaced as a distinct, loud outcome.
    unknown: bool = False


def emergency_close_all(
    broker,
    symbols=SYMBOLS,
    cancel_orders: bool = True,
    notify=_default_notify,
) -> list:
    """
    Market-close all open positions across ``symbols`` ∪ local-state symbols.
    Returns one CloseResult per symbol that had an open position. Never raises
    for a single-symbol failure — it records the error and moves on so one bad
    symbol can't block closing the rest.
    """
    try:
        local = load_state()
    except Exception:
        local = {}
    universe = list(dict.fromkeys(list(symbols) + list(local.keys())))
    # The kill-all itself is a critical operator action — stamp the whole
    # attempt so /api/logs records it even if every per-symbol close then fails.
    log_event(_OBS, "emergency_close_start", level="critical", universe=universe)

    results: list = []
    closed_symbols: list = []

    for sym in universe:
        try:
            status, live = _query_position(broker, sym)
        except Exception as e:
            results.append(
                CloseResult(
                    sym, attempted=False, closed=False, detail=f"position query failed: {e}"
                )
            )
            log_event(
                _OBS,
                "emergency_close_failed",
                level="error",
                symbol=sym,
                reason=f"query failed: {e}",
            )
            continue
        # A kill switch must never read "couldn't reach the exchange" as "flat":
        # ``get_position`` collapses an API error to ``None`` exactly like a flat
        # book (the hazard fixed in reconcile, PR #175). Surface UNKNOWN loudly
        # so the operator knows a position may still be open, rather than
        # silently skipping it and reporting "no open positions found".
        if status == "unknown":
            results.append(
                CloseResult(
                    sym,
                    attempted=False,
                    closed=False,
                    unknown=True,
                    detail="position state UNKNOWN (API error) — could not confirm flat",
                )
            )
            log.error(
                f"[red]Emergency close: {sym} position state UNKNOWN — "
                f"could NOT confirm flat; a position may still be open[/red]"
            )
            continue
        if live is None:
            continue  # genuinely flat — nothing open

        side = _exchange_side(live)
        size = _exchange_size(live)
        if size <= 0:
            continue

        if cancel_orders:
            try:
                broker.cancel_all(sym)
            except Exception as e:
                log.warning(f"cancel_all {sym} failed (continuing to close): {e}")

        try:
            order = broker.close_position(sym, side, size)
            ok = order is not None
            results.append(
                CloseResult(
                    sym,
                    attempted=True,
                    closed=ok,
                    side=side,
                    size=size,
                    detail="closed" if ok else "close_position returned None",
                )
            )
            if ok:
                closed_symbols.append(sym)
                log.info(f"[cyan]Emergency-closed {sym} {side} {size}[/cyan]")
                log_event(
                    _OBS, "emergency_closed", level="critical", symbol=sym, side=side, size=size
                )
            else:
                # Broker accepted the call but returned no order — the position
                # may still be open. Flag it as a failure for the operator.
                log_event(
                    _OBS,
                    "emergency_close_failed",
                    level="error",
                    symbol=sym,
                    side=side,
                    size=size,
                    reason="close_position returned None",
                )
        except Exception as e:
            results.append(
                CloseResult(
                    sym,
                    attempted=True,
                    closed=False,
                    side=side,
                    size=size,
                    detail=f"close failed: {e}",
                )
            )
            log.error(f"[red]Emergency close failed for {sym}: {e}[/red]")
            log_event(
                _OBS,
                "emergency_close_failed",
                level="error",
                symbol=sym,
                side=side,
                size=size,
                reason=str(e),
            )

    # Update local state: drop everything we successfully closed.
    if closed_symbols and local:
        rm = RiskManager()
        rm.open_positions = dict(local)
        for sym in closed_symbols:
            rm.close_position(sym)
        try:
            save_state(rm)
        except Exception as e:  # pragma: no cover - defensive
            log.error(f"failed to persist state after emergency close: {e}")

    n_closed = sum(1 for r in results if r.closed)
    n_failed = sum(1 for r in results if r.attempted and not r.closed)
    n_unknown = sum(1 for r in results if r.unknown)
    log_event(
        _OBS,
        "emergency_close_summary",
        level="critical",
        n_closed=n_closed,
        n_failed=n_failed,
        n_unknown=n_unknown,
        n_results=len(results),
    )
    if notify:
        if results:
            msg = f"🛑 EMERGENCY CLOSE: {n_closed} position(s) closed, {n_failed} failed"
            if n_unknown:
                msg += f", {n_unknown} UNKNOWN (exchange unreadable — may still be open)"
            notify(msg, level="critical")
        else:
            notify("🛑 EMERGENCY CLOSE: no open positions found", level="warning")

    return results


def _build_broker(testnet: bool):
    from execution.broker import Broker

    return Broker(testnet=testnet)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Emergency close all open positions (kill switch)")
    ap.add_argument("--yes", action="store_true", help="skip confirmation prompt")
    ap.add_argument(
        "--mainnet", action="store_true", help="use mainnet broker (default follows TESTNET env)"
    )
    ap.add_argument(
        "--no-cancel", action="store_true", help="do not cancel resting orders before closing"
    )
    args = ap.parse_args(argv)

    testnet = TESTNET and not args.mainnet
    net = "TESTNET" if testnet else "MAINNET"
    if not args.yes:
        log.warning(
            f"[bold red]EMERGENCY CLOSE on {net} — this will market-close ALL positions.[/bold red]"
        )
        confirm = input("Type 'CLOSE' to confirm: ")
        if confirm.strip() != "CLOSE":
            log.info("Aborted.")
            return 1

    broker = _build_broker(testnet=testnet)
    results = emergency_close_all(broker, cancel_orders=not args.no_cancel)

    if not results:
        log.info("No open positions to close.")
        return 0
    for r in results:
        status = "closed" if r.closed else f"FAILED ({r.detail})"
        log.info(f"  {r.symbol} {r.side} {r.size}: {status}")
    # Exit non-zero on a failed close OR an UNKNOWN read — both mean a position
    # may still be open, so a cron/operator must not see this as a clean success.
    unresolved = [r for r in results if (r.attempted and not r.closed) or r.unknown]
    return 1 if unresolved else 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
