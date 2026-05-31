"""
Live metrics & realised-funding tracking.

The live trader writes a liveness heartbeat each tick (``live/heartbeat.py``) but
keeps no *history* of how the book is doing. This module fills that gap: it
records a time-series of account equity, open (unrealised) PnL, realised PnL and
realised funding to a small SQLite DB on every heartbeat tick, so the desk can
plot an equity curve and — critically — watch realised funding against the
~0.7 bp/8h break-even the TSMOM book was validated against (RUNBOOK §8).

Two tables:
  * ``metrics_snapshots`` — one row per tick: equity, open_pnl, realized_pnl,
    funding_paid (this interval), cumulative_funding, breakeven_funding
    (cumulative break-even accrual) and the open-position count.
  * ``position_funding`` — one row per open position per tick: symbol, side,
    notional, funding_paid (interval, pro-rata if not itemised), breakeven
    (cumulative budget for that position) and hours_held.

Funding break-even model
-------------------------
A trend follower tends to sit on the crowded side that *pays* funding, so
realised funding is a holding cost. The strategy's modeled edge assumes that
drag stays at/below ``FUNDING_BREAKEVEN_BPS`` (0.7 bp) per 8h on the open
notional. We accrue a running "break-even budget" by integrating that rate over
time against the open notional, and compare it to the cumulative realised
funding the exchange actually charged:

    budget_increment = sum(open notional) * (bps/1e4) * (Δhours / 8)

While ``cumulative_funding <= breakeven_funding`` the book is *green* (on or
under break-even); above it the edge erodes and the status flips *red*. Once
realised funding exceeds break-even by more than ``FUNDING_ALERT_OVERSHOOT``
(20%) the alerter fires (throttled).

Both cumulative figures and the last-record clock are persisted, so a process
restart resumes the accrual rather than resetting it. The clock and alerter are
injectable so tests never touch the wall clock or the network.
"""

from __future__ import annotations

import os
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, Optional

from config.settings import (
    METRICS_DB_FILE,
    FUNDING_BREAKEVEN_BPS,
    FUNDING_ALERT_OVERSHOOT,
)
from utils.logger import get_logger

log = get_logger("metrics")

Clock = Callable[[], float]

_FUNDING_INTERVAL_HOURS = 8.0  # Bybit settles funding every 8h


class MetricsRecorder:
    """Records live equity/PnL/funding snapshots to SQLite. Thread-safe."""

    def __init__(
        self,
        db_path: str | os.PathLike = METRICS_DB_FILE,
        breakeven_bps: float = FUNDING_BREAKEVEN_BPS,
        alert_overshoot: float = FUNDING_ALERT_OVERSHOOT,
        alerter: object | None = None,
        clock: Optional[Clock] = None,
    ):
        self.db_path = Path(db_path)
        self.breakeven_bps = float(breakeven_bps)
        self.alert_overshoot = float(alert_overshoot)
        self._alerter = alerter  # resolved lazily so import stays cheap
        self._clock: Clock = clock or time.time
        self._lock = threading.Lock()
        self._init_db()
        # Resume cumulative accruals + the interval clock from the last snapshot.
        last = self.latest()
        if last is not None:
            self._cum_funding = float(last["cumulative_funding"])
            self._cum_breakeven = float(last["breakeven_funding"])
            self._last_epoch: float | None = float(last["epoch"])
        else:
            self._cum_funding = 0.0
            self._cum_breakeven = 0.0
            self._last_epoch = None

    # ── persistence ────────────────────────────────────────────────────────
    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        try:
            with self._connect() as conn:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS metrics_snapshots (
                        id                  INTEGER PRIMARY KEY AUTOINCREMENT,
                        ts                  TEXT NOT NULL,
                        epoch               REAL NOT NULL,
                        equity              REAL NOT NULL,
                        open_pnl            REAL NOT NULL DEFAULT 0,
                        realized_pnl        REAL NOT NULL DEFAULT 0,
                        funding_paid        REAL NOT NULL DEFAULT 0,
                        cumulative_funding  REAL NOT NULL DEFAULT 0,
                        breakeven_funding   REAL NOT NULL DEFAULT 0,
                        open_positions      INTEGER NOT NULL DEFAULT 0
                    )
                    """)
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_snap_epoch " "ON metrics_snapshots(epoch)"
                )
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS position_funding (
                        id            INTEGER PRIMARY KEY AUTOINCREMENT,
                        ts            TEXT NOT NULL,
                        epoch         REAL NOT NULL,
                        symbol        TEXT NOT NULL,
                        side          TEXT NOT NULL,
                        notional      REAL NOT NULL DEFAULT 0,
                        funding_paid  REAL NOT NULL DEFAULT 0,
                        breakeven     REAL NOT NULL DEFAULT 0,
                        hours_held    REAL NOT NULL DEFAULT 0
                    )
                    """)
                # One row per leg moved per rebalance — maker-first execution
                # observability so the maker-fill-rate / slippage can be tracked
                # against the ~10.5% breakeven from EXECUTION_FINDINGS.md.
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS executions (
                        id                       INTEGER PRIMARY KEY AUTOINCREMENT,
                        ts                       TEXT NOT NULL,
                        epoch                    REAL NOT NULL,
                        symbol                   TEXT NOT NULL,
                        side                     TEXT NOT NULL,
                        target_contracts         REAL NOT NULL DEFAULT 0,
                        maker_filled             REAL NOT NULL DEFAULT 0,
                        taker_filled             REAL NOT NULL DEFAULT 0,
                        slippage_vs_arrival_bps  REAL,
                        attempts                 INTEGER NOT NULL DEFAULT 0,
                        crossed_reason           TEXT NOT NULL DEFAULT ''
                    )
                    """)
                conn.execute("CREATE INDEX IF NOT EXISTS idx_exec_epoch ON executions(epoch)")
        except Exception as e:
            log.error(f"metrics DB init failed: {e}")

    # ── recording ──────────────────────────────────────────────────────────
    def record(
        self,
        equity: float,
        open_pnl: float = 0.0,
        realized_pnl: float = 0.0,
        funding_paid: float = 0.0,
        positions: Optional[Iterable[dict]] = None,
        now: Optional[float] = None,
    ) -> dict:
        """
        Append one snapshot and return it as a dict.

        Args:
            equity: account equity (wallet + unrealised) in USDT.
            open_pnl: total unrealised PnL across open positions.
            realized_pnl: booked PnL (closed trades, fees, funding).
            funding_paid: realised funding settled **this interval** (positive =
                account paid). Accrues into ``cumulative_funding``.
            positions: open positions, each a dict with ``symbol``, ``side``,
                ``notional``, ``hours_held`` and optionally ``funding_paid``
                (interval funding for that leg — pro-rata by notional if absent).
            now: epoch override for deterministic tests.

        The break-even budget grows by ``Σnotional * bps/1e4 * Δhours/8`` where
        ``Δhours`` is the time since the previous record. Fires the funding
        alert when cumulative funding runs ``alert_overshoot`` past the budget.
        """
        positions = list(positions or [])
        with self._lock:
            now_epoch = float(now if now is not None else self._clock())
            # Elapsed since last record drives the break-even accrual. First ever
            # record has no prior interval, so it accrues nothing.
            if self._last_epoch is None:
                delta_hours = 0.0
            else:
                delta_hours = max(0.0, (now_epoch - self._last_epoch) / 3600.0)

            total_notional = sum(abs(float(p.get("notional", 0.0))) for p in positions)
            rate = self.breakeven_bps / 1e4
            budget_increment = total_notional * rate * (delta_hours / _FUNDING_INTERVAL_HOURS)

            self._cum_funding += float(funding_paid)
            self._cum_breakeven += budget_increment
            self._last_epoch = now_epoch

            ts_iso = datetime.fromtimestamp(now_epoch, tz=timezone.utc).isoformat()
            snapshot = {
                "ts": ts_iso,
                "epoch": now_epoch,
                "equity": float(equity),
                "open_pnl": float(open_pnl),
                "realized_pnl": float(realized_pnl),
                "funding_paid": float(funding_paid),
                "cumulative_funding": self._cum_funding,
                "breakeven_funding": self._cum_breakeven,
                "open_positions": len(positions),
            }
            self._persist(snapshot, positions, funding_paid, now_epoch, ts_iso)

        # Alert outside the lock (the alerter has its own lock + network I/O).
        self._maybe_alert_funding()
        return snapshot

    def _persist(
        self,
        snapshot: dict,
        positions: list[dict],
        interval_funding: float,
        now_epoch: float,
        ts_iso: str,
    ) -> None:
        try:
            with self._connect() as conn:
                conn.execute(
                    "INSERT INTO metrics_snapshots "
                    "(ts, epoch, equity, open_pnl, realized_pnl, funding_paid, "
                    " cumulative_funding, breakeven_funding, open_positions) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        snapshot["ts"],
                        snapshot["epoch"],
                        snapshot["equity"],
                        snapshot["open_pnl"],
                        snapshot["realized_pnl"],
                        snapshot["funding_paid"],
                        snapshot["cumulative_funding"],
                        snapshot["breakeven_funding"],
                        snapshot["open_positions"],
                    ),
                )
                rate = self.breakeven_bps / 1e4
                total_notional = sum(abs(float(p.get("notional", 0.0))) for p in positions)
                for p in positions:
                    notional = abs(float(p.get("notional", 0.0)))
                    hours_held = max(0.0, float(p.get("hours_held", 0.0)))
                    # Per-leg interval funding: use itemised value if provided,
                    # else split the interval total pro-rata by notional.
                    if "funding_paid" in p and p["funding_paid"] is not None:
                        leg_funding = float(p["funding_paid"])
                    elif total_notional > 0:
                        leg_funding = interval_funding * (notional / total_notional)
                    else:
                        leg_funding = 0.0
                    # Cumulative break-even budget over the leg's whole life.
                    breakeven = notional * rate * (hours_held / _FUNDING_INTERVAL_HOURS)
                    conn.execute(
                        "INSERT INTO position_funding "
                        "(ts, epoch, symbol, side, notional, funding_paid, breakeven, hours_held) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            ts_iso,
                            now_epoch,
                            str(p.get("symbol", "?")),
                            str(p.get("side", "?")),
                            notional,
                            leg_funding,
                            breakeven,
                            hours_held,
                        ),
                    )
        except Exception as e:
            log.error(f"metrics persist failed: {e}")

    # ── execution observability ────────────────────────────────────────────
    def record_executions(
        self, legs: Optional[Iterable[dict]] = None, now: Optional[float] = None
    ) -> int:
        """Persist one ``executions`` row per moved leg (from ``trader.last_fills
        ['legs']``). Returns the number of rows written. Legs with no contracts
        moved are skipped. Best-effort: a DB error logs and returns 0."""
        legs = list(legs or [])
        if not legs:
            return 0
        with self._lock:
            now_epoch = float(now if now is not None else self._clock())
            ts_iso = datetime.fromtimestamp(now_epoch, tz=timezone.utc).isoformat()
        rows = 0
        try:
            with self._connect() as conn:
                for leg in legs:
                    maker = float(leg.get("maker_filled", 0.0) or 0.0)
                    taker = float(leg.get("taker_filled", 0.0) or 0.0)
                    if maker + taker <= 0 and float(leg.get("target_contracts", 0.0) or 0.0) <= 0:
                        continue
                    slip = leg.get("slippage_vs_arrival_bps")
                    conn.execute(
                        "INSERT INTO executions "
                        "(ts, epoch, symbol, side, target_contracts, maker_filled, "
                        " taker_filled, slippage_vs_arrival_bps, attempts, crossed_reason) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            ts_iso,
                            now_epoch,
                            str(leg.get("symbol", "?")),
                            str(leg.get("side", "?")),
                            float(leg.get("target_contracts", 0.0) or 0.0),
                            maker,
                            taker,
                            float(slip) if slip is not None else None,
                            int(leg.get("attempts", 0) or 0),
                            str(leg.get("crossed_reason", "")),
                        ),
                    )
                    rows += 1
        except Exception as e:
            log.error(f"metrics executions persist failed: {e}")
            return 0
        return rows

    def execution_summary(self, lookback: int = 200) -> dict:
        """Rolling maker-fill-rate and mean slippage-vs-arrival over the most
        recent ``lookback`` execution rows — the read that says whether live
        maker-first clears the ~10.5% breakeven maker-fill from the study."""
        empty = {
            "n_legs": 0,
            "maker_fill_rate": None,
            "mean_slippage_vs_arrival_bps": None,
            "taker_cross_rate": None,
        }
        try:
            with self._connect() as conn:
                cur = conn.execute(
                    "SELECT maker_filled, taker_filled, slippage_vs_arrival_bps, "
                    "crossed_reason FROM executions ORDER BY epoch DESC LIMIT ?",
                    (int(lookback),),
                )
                rows = cur.fetchall()
        except Exception as e:
            log.error(f"metrics execution_summary failed: {e}")
            return empty
        if not rows:
            return empty
        tot_maker = tot_qty = 0.0
        slips: list[float] = []
        n_taker_cross = 0
        for r in rows:
            maker = float(r["maker_filled"] or 0.0)
            taker = float(r["taker_filled"] or 0.0)
            tot_maker += maker
            tot_qty += maker + taker
            if r["slippage_vs_arrival_bps"] is not None:
                slips.append(float(r["slippage_vs_arrival_bps"]))
            if taker > 0:
                n_taker_cross += 1
        return {
            "n_legs": len(rows),
            "maker_fill_rate": (tot_maker / tot_qty) if tot_qty > 0 else None,
            "mean_slippage_vs_arrival_bps": (sum(slips) / len(slips)) if slips else None,
            "taker_cross_rate": n_taker_cross / len(rows),
        }

    def _resolve_alerter(self):
        if self._alerter is not None:
            return self._alerter
        try:
            from live.alerter import get_alerter

            return get_alerter()
        except Exception:  # pragma: no cover - defensive
            return None

    def _maybe_alert_funding(self) -> bool:
        budget = self._cum_breakeven
        if budget <= 0:
            return False
        overshoot = (self._cum_funding - budget) / budget
        if overshoot <= self.alert_overshoot:
            return False
        alerter = self._resolve_alerter()
        if alerter is None or not hasattr(alerter, "alert_funding_breakeven"):
            return False
        try:
            return bool(alerter.alert_funding_breakeven(self._cum_funding, budget, overshoot))
        except Exception as e:  # pragma: no cover - defensive
            log.warning(f"funding alert failed: {e}")
            return False

    # ── queries ──────────────────────────────────────────────────────────────
    def latest(self) -> Optional[dict]:
        """Most-recent snapshot, or None if the table is empty."""
        try:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT * FROM metrics_snapshots ORDER BY id DESC LIMIT 1"
                ).fetchone()
            return dict(row) if row else None
        except Exception as e:
            log.error(f"metrics latest read failed: {e}")
            return None

    def equity_curve(self, days: int = 30, now: Optional[float] = None) -> list[dict]:
        """Snapshots from the last ``days`` days, oldest first."""
        now_epoch = float(now if now is not None else self._clock())
        cutoff = now_epoch - days * 86400.0
        try:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT ts, epoch, equity, open_pnl, realized_pnl, "
                    "cumulative_funding, breakeven_funding, open_positions "
                    "FROM metrics_snapshots WHERE epoch >= ? ORDER BY epoch ASC",
                    (cutoff,),
                ).fetchall()
            return [dict(r) for r in rows]
        except Exception as e:
            log.error(f"metrics equity_curve read failed: {e}")
            return []

    def funding_status(self) -> dict:
        """Current cumulative funding vs break-even and a green/red verdict."""
        last = self.latest()
        cum = float(last["cumulative_funding"]) if last else self._cum_funding
        budget = float(last["breakeven_funding"]) if last else self._cum_breakeven
        ratio = (cum / budget) if budget > 0 else 0.0
        return {
            "cumulative_funding": cum,
            "breakeven_funding": budget,
            "ratio": ratio,
            "over_breakeven": cum > budget,
            "status": "red" if cum > budget else "green",
        }


# ── module-level singleton built from config ───────────────────────────────────
_recorder: Optional[MetricsRecorder] = None
_recorder_lock = threading.Lock()


def get_recorder() -> MetricsRecorder:
    """Return the process-wide MetricsRecorder, built from config on first use."""
    global _recorder
    if _recorder is None:
        with _recorder_lock:
            if _recorder is None:
                _recorder = MetricsRecorder()
    return _recorder


# ── live-trader integration ─────────────────────────────────────────────────────
def _position_notional_and_pnl(broker, symbol: str, pos) -> tuple[float, float]:
    """Best-effort (notional, unrealised_pnl) for an open position.

    Prefers the exchange's own position report (mark price + unrealised PnL);
    falls back to the locally tracked entry/size when the broker can't answer
    (e.g. a test mock without ``get_position_state``).
    """
    notional = abs(float(getattr(pos, "entry", 0.0)) * float(getattr(pos, "size", 0.0)))
    open_pnl = 0.0
    state_fn = getattr(broker, "get_position_state", None)
    if state_fn is not None:
        try:
            result = state_fn(symbol)
            live = getattr(result, "position", None) or {}
            n = live.get("notional")
            if n is not None:
                notional = abs(float(n))
            elif live.get("contracts") and live.get("markPrice"):
                notional = abs(float(live["contracts"]) * float(live["markPrice"]))
            upnl = live.get("unrealizedPnl")
            if upnl is not None:
                open_pnl = float(upnl)
        except Exception:
            pass
    return notional, open_pnl


def record_from_trader(recorder: MetricsRecorder, trader, now: Optional[float] = None) -> dict:
    """
    Gather a snapshot from a live ``LiveTrader`` and record it. Best-effort:
    every external call is guarded so a metrics hiccup never breaks the loop.

    Equity comes from the risk manager (already refreshed from the exchange this
    tick); open PnL and notionals from the exchange position reports; realised
    funding from the broker's funding history since the last record; realised
    PnL is the residual (equity − initial − open PnL), i.e. everything already
    booked into the balance.
    """
    risk = trader.risk
    broker = trader.broker
    equity = float(getattr(risk, "equity", 0.0))

    positions: list[dict] = []
    open_pnl_total = 0.0
    funding_total = 0.0
    since_ms: Optional[int] = None
    if recorder._last_epoch is not None:
        since_ms = int(recorder._last_epoch * 1000)
    funding_fn = getattr(broker, "fetch_funding_paid", None)
    now_dt = datetime.now(timezone.utc)

    for sym, pos in list(getattr(risk, "open_positions", {}).items()):
        notional, open_pnl = _position_notional_and_pnl(broker, sym, pos)
        open_pnl_total += open_pnl
        entry_time = getattr(pos, "entry_time", None)
        hours_held = 0.0
        if isinstance(entry_time, datetime):
            et = entry_time if entry_time.tzinfo else entry_time.replace(tzinfo=timezone.utc)
            hours_held = max(0.0, (now_dt - et).total_seconds() / 3600.0)
        leg_funding = None
        if funding_fn is not None:
            try:
                leg_funding = float(funding_fn(sym, since_ms))
                funding_total += leg_funding
            except Exception:
                leg_funding = None
        positions.append(
            {
                "symbol": sym,
                "side": getattr(pos, "side", "?"),
                "notional": notional,
                "hours_held": hours_held,
                "funding_paid": leg_funding,
            }
        )

    initial = float(getattr(risk, "_peak_equity", equity)) if equity else equity
    # Prefer a stable baseline: the first recorded equity if we have history.
    first = None
    try:
        with recorder._connect() as conn:
            row = conn.execute(
                "SELECT equity FROM metrics_snapshots ORDER BY id ASC LIMIT 1"
            ).fetchone()
            if row:
                first = float(row["equity"])
    except Exception:
        first = None
    baseline = first if first is not None else initial
    realized_pnl = equity - baseline - open_pnl_total

    return recorder.record(
        equity=equity,
        open_pnl=open_pnl_total,
        realized_pnl=realized_pnl,
        funding_paid=funding_total,
        positions=positions,
        now=now,
    )
