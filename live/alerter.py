"""
Alerting & notifications for the live trading engine.

Sends operational alerts (new signals, position open/close, drawdown breaches,
deploy-gate flips, daily P&L summaries) over a generic JSON webhook that is
compatible with Slack, Discord and ntfy.sh, with graceful degradation:

  1. **Webhook** (``ALERT_WEBHOOK_URL``) — generic POST of a JSON body that
     carries both ``text`` (Slack) and ``content`` (Discord) keys plus the
     structured fields, so the same endpoint works for either service.
  2. **ntfy.sh** (``NTFY_TOPIC``) — if set, also push a mobile notification to
     ``{NTFY_SERVER}/{NTFY_TOPIC}`` (free, no signup for basic use).
  3. **Log fallback** — if neither a webhook nor ntfy is configured (or every
     configured transport fails), the alert is appended to ``alerts.log`` with
     a UTC timestamp so nothing is silently lost.

Cross-cutting behaviour:
  * **Throttling** — the same alert (keyed by ``dedup_key``, default the alert
    type) is sent at most once per ``ALERT_THROTTLE_SEC`` (default 1 hour) so a
    flapping condition can't spam the channel.
  * **History** — every *sent* alert is persisted to a small SQLite DB
    (``data/alerts.db``), trimmed to the last 100 rows, and exposed by the
    dashboard at ``GET /api/alerts``.

The HTTP transport is injectable (``http_post``) and the clock is injectable
(``clock``) so tests never touch the network or the wall clock.

Usage:
    from live.alerter import get_alerter
    a = get_alerter()
    a.alert_signal("ETH/USDT", "long", 0.82)
    a.alert_drawdown(0.11)            # fires the 5% and 10% thresholds once each
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timezone, date
from pathlib import Path
from typing import Callable, Optional
from urllib.request import Request, urlopen
from urllib.error import URLError

from config.settings import (
    ALERT_WEBHOOK_URL,
    NTFY_TOPIC,
    NTFY_SERVER,
    ALERT_LOG_FILE,
    ALERT_DB_FILE,
    ALERT_THROTTLE_SEC,
)
from utils.logger import get_logger

log = get_logger("alerter")

# Drawdown thresholds (fraction of peak equity) that trigger an alert, ascending.
DD_THRESHOLDS = (0.05, 0.10, 0.15)

# ntfy priority + emoji tags per level (purely cosmetic on the push).
_NTFY_PRIORITY = {"info": "3", "success": "3", "warning": "4", "critical": "5"}
_NTFY_TAGS = {
    "info": "information_source",
    "success": "white_check_mark",
    "warning": "warning",
    "critical": "rotating_light",
}

# Number of alerts retained in the history DB.
HISTORY_LIMIT = 100

HttpPost = Callable[[str, bytes, dict], int]
Clock = Callable[[], float]


def _default_http_post(url: str, data: bytes, headers: dict) -> int:
    """Blocking POST with no third-party deps. Returns the HTTP status code."""
    req = Request(url, data=data, headers=headers, method="POST")
    with urlopen(req, timeout=10) as resp:
        return int(getattr(resp, "status", 0) or resp.getcode())


@dataclass
class Alert:
    ts: str  # ISO-8601 UTC
    type: str
    level: str
    title: str
    message: str
    data: dict


class Alerter:
    """Sends + records operational alerts. Thread-safe for the trading loop."""

    def __init__(
        self,
        webhook_url: Optional[str] = None,
        ntfy_topic: Optional[str] = None,
        ntfy_server: str = NTFY_SERVER,
        log_file: str | os.PathLike = ALERT_LOG_FILE,
        db_path: str | os.PathLike = ALERT_DB_FILE,
        throttle_sec: float = ALERT_THROTTLE_SEC,
        http_post: Optional[HttpPost] = None,
        clock: Optional[Clock] = None,
    ):
        self.webhook_url = webhook_url
        self.ntfy_topic = ntfy_topic
        self.ntfy_server = ntfy_server.rstrip("/")
        self.log_file = Path(log_file)
        self.db_path = Path(db_path)
        self.throttle_sec = float(throttle_sec)
        self._http_post = http_post or _default_http_post
        # default clock = monotonic wall time; injectable for deterministic tests
        if clock is not None:
            self._clock = clock
        else:
            import time

            self._clock = time.time

        self._lock = threading.Lock()
        self._last_sent: dict[str, float] = {}  # dedup_key -> last send ts
        self._dd_alerted: set[float] = set()  # drawdown thresholds fired
        self._last_gate_status: Optional[bool] = None  # last seen deploy-gate state
        self._last_summary_day: Optional[date] = None  # last daily-summary date

        self._init_db()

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
                    CREATE TABLE IF NOT EXISTS alerts (
                        id      INTEGER PRIMARY KEY AUTOINCREMENT,
                        ts      TEXT NOT NULL,
                        type    TEXT NOT NULL,
                        level   TEXT NOT NULL,
                        title   TEXT NOT NULL,
                        message TEXT NOT NULL,
                        data    TEXT NOT NULL DEFAULT '{}'
                    )
                    """)
        except Exception as e:
            log.error(f"alert DB init failed: {e}")

    def _persist(self, alert: Alert) -> None:
        try:
            with self._connect() as conn:
                conn.execute(
                    "INSERT INTO alerts (ts, type, level, title, message, data) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        alert.ts,
                        alert.type,
                        alert.level,
                        alert.title,
                        alert.message,
                        json.dumps(alert.data),
                    ),
                )
                # keep only the most recent HISTORY_LIMIT rows
                conn.execute(
                    "DELETE FROM alerts WHERE id NOT IN "
                    "(SELECT id FROM alerts ORDER BY id DESC LIMIT ?)",
                    (HISTORY_LIMIT,),
                )
        except Exception as e:
            log.error(f"alert persist failed: {e}")

    def get_history(self, limit: int = HISTORY_LIMIT) -> list[dict]:
        """Return up to `limit` most-recent alerts, newest first."""
        try:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT ts, type, level, title, message, data "
                    "FROM alerts ORDER BY id DESC LIMIT ?",
                    (int(limit),),
                ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                try:
                    d["data"] = json.loads(d["data"])
                except (json.JSONDecodeError, TypeError):
                    d["data"] = {}
                out.append(d)
            return out
        except Exception as e:
            log.error(f"alert history read failed: {e}")
            return []

    # ── transports ───────────────────────────────────────────────────────────
    def _send_webhook(self, alert: Alert) -> bool:
        """Generic JSON POST compatible with Slack (`text`) and Discord (`content`)."""
        body = f"{alert.title}\n{alert.message}" if alert.message else alert.title
        payload = {
            "text": body,  # Slack
            "content": body,  # Discord
            "title": alert.title,
            "type": alert.type,
            "level": alert.level,
            "data": alert.data,
            "ts": alert.ts,
        }
        try:
            status = self._http_post(
                self.webhook_url,
                json.dumps(payload).encode(),
                {"Content-Type": "application/json"},
            )
            return 200 <= status < 300
        except (URLError, Exception) as e:
            log.warning(f"webhook send failed: {e}")
            return False

    def _send_ntfy(self, alert: Alert) -> bool:
        """Push a mobile notification via ntfy.sh (message is the raw body)."""
        url = f"{self.ntfy_server}/{self.ntfy_topic}"
        headers = {
            "Title": alert.title,
            "Priority": _NTFY_PRIORITY.get(alert.level, "3"),
            "Tags": _NTFY_TAGS.get(alert.level, ""),
            "Content-Type": "text/plain; charset=utf-8",
        }
        try:
            status = self._http_post(url, (alert.message or alert.title).encode(), headers)
            return 200 <= status < 300
        except (URLError, Exception) as e:
            log.warning(f"ntfy send failed: {e}")
            return False

    def _log_fallback(self, alert: Alert) -> None:
        """Append the alert to alerts.log — the no-transport / all-failed sink."""
        try:
            self.log_file.parent.mkdir(parents=True, exist_ok=True)
            line = (
                f"{alert.ts} [{alert.level.upper()}] {alert.type} | "
                f"{alert.title} | {alert.message}\n"
            )
            with self.log_file.open("a", encoding="utf-8") as f:
                f.write(line)
        except Exception as e:
            log.error(f"alert log fallback failed: {e}")

    # ── core dispatch ──────────────────────────────────────────────────────────
    def send(
        self,
        type: str,
        title: str,
        message: str = "",
        level: str = "info",
        dedup_key: Optional[str] = None,
        data: Optional[dict] = None,
        throttle: bool = True,
    ) -> bool:
        """
        Dispatch an alert through the configured transports.

        Returns True if the alert was sent (or logged), False if throttled.
        Throttling is keyed by `dedup_key` (defaults to `type`): the same key is
        suppressed for `throttle_sec` after a send.
        """
        key = dedup_key or type
        with self._lock:
            now = self._clock()
            if throttle:
                last = self._last_sent.get(key)
                if last is not None and (now - last) < self.throttle_sec:
                    log.debug(
                        f"alert throttled: {key} " f"({now - last:.0f}s < {self.throttle_sec:.0f}s)"
                    )
                    return False
            self._last_sent[key] = now

        alert = Alert(
            ts=datetime.now(timezone.utc).isoformat(),
            type=type,
            level=level,
            title=title,
            message=message,
            data=data or {},
        )
        self._persist(alert)

        delivered = False
        if self.webhook_url:
            delivered = self._send_webhook(alert) or delivered
        if self.ntfy_topic:
            delivered = self._send_ntfy(alert) or delivered
        if not delivered:
            # nothing configured, or every transport failed → never lose the alert
            self._log_fallback(alert)
        return True

    # ── semantic alert helpers ─────────────────────────────────────────────────
    def alert_signal(self, asset: str, direction: str, strength: float) -> bool:
        arrow = "🟢" if str(direction).lower() in ("long", "buy", "1") else "🔴"
        return self.send(
            type="signal",
            title=f"{arrow} New signal: {asset}",
            message=f"{direction.upper()} | strength {strength:+.2f}",
            level="info",
            dedup_key=f"signal:{asset}:{direction}",
            data={"asset": asset, "direction": direction, "strength": strength},
        )

    def alert_position_opened(
        self, symbol: str, side: str, size: float, entry: float, sl: float, tp: float
    ) -> bool:
        rr = abs(tp - entry) / abs(entry - sl) if abs(entry - sl) > 0 else 0.0
        return self.send(
            type="position_open",
            title=f"📈 Position opened: {symbol}",
            message=(
                f"{side.upper()} {size:.4f} @ {entry:.2f}\n"
                f"SL {sl:.2f}  TP {tp:.2f}  R:R {rr:.2f}"
            ),
            level="info",
            dedup_key=f"position_open:{symbol}",
            data={
                "symbol": symbol,
                "side": side,
                "size": size,
                "entry": entry,
                "sl": sl,
                "tp": tp,
                "rr": rr,
            },
        )

    def alert_position_closed(
        self, symbol: str, side: str, pnl: float, pnl_pct: float, reason: str
    ) -> bool:
        return self.send(
            type="position_close",
            title=f"📉 Position closed: {symbol}",
            message=(
                f"{side.upper()} | PnL {pnl:+.2f} USDT ({pnl_pct:+.2%})\n" f"Reason: {reason}"
            ),
            level="success" if pnl > 0 else "warning",
            dedup_key=f"position_close:{symbol}",
            data={"symbol": symbol, "side": side, "pnl": pnl, "pnl_pct": pnl_pct, "reason": reason},
        )

    def alert_drawdown(self, dd: float) -> list[float]:
        """
        Alert on crossing 5% / 10% / 15% drawdown thresholds.

        `dd` is the current drawdown as a positive fraction (0.07 == 7% below
        peak). Each threshold fires at most once until equity recovers back
        under 5%, at which point the latches reset. Returns the thresholds that
        fired on this call.
        """
        fired: list[float] = []
        # Recovery: dropped back below the smallest threshold → re-arm everything.
        if dd < DD_THRESHOLDS[0]:
            if self._dd_alerted:
                log.info("drawdown recovered below 5% — re-arming DD alerts")
            self._dd_alerted.clear()
            return fired

        for thr in DD_THRESHOLDS:
            if dd >= thr and thr not in self._dd_alerted:
                self._dd_alerted.add(thr)
                # Per-threshold dedup_key + throttle disabled: the latch set
                # already guarantees one alert per threshold per breach episode.
                sent = self.send(
                    type="drawdown",
                    title=f"⚠️ Drawdown {thr:.0%} breached",
                    message=f"Current drawdown {dd:.2%} (peak-to-trough)",
                    level="critical" if thr >= 0.15 else "warning",
                    dedup_key=f"drawdown:{thr}",
                    data={"drawdown": dd, "threshold": thr},
                    throttle=False,
                )
                if sent:
                    fired.append(thr)
        return fired

    def alert_gate_status(self, passed: bool) -> bool:
        """
        Alert when the deploy gate flips (PASS→FAIL or FAIL→PASS).

        First observation establishes the baseline silently; only transitions
        emit an alert.
        """
        prev = self._last_gate_status
        self._last_gate_status = bool(passed)
        if prev is None or prev == bool(passed):
            return False
        return self.send(
            type="gate_status",
            title=("✅ Deploy gate now PASS" if passed else "🛑 Deploy gate now FAIL"),
            message=f"Gate status changed: {'FAIL' if prev else 'PASS'} → "
            f"{'PASS' if passed else 'FAIL'}",
            level="success" if passed else "critical",
            dedup_key="gate_status",
            data={"passed": bool(passed), "previous": bool(prev)},
            throttle=False,  # transitions are inherently rare; never suppress
        )

    def alert_daily_pnl(self, pnl: float, pnl_pct: float, equity: float) -> bool:
        """Emit a daily P&L summary (intended to be called at/after midnight UTC)."""
        return self.send(
            type="daily_pnl",
            title="🗓️ Daily P&L summary",
            message=(f"PnL {pnl:+.2f} USDT ({pnl_pct:+.2%})\n" f"Equity {equity:.2f} USDT"),
            level="info",
            dedup_key="daily_pnl",
            data={"pnl": pnl, "pnl_pct": pnl_pct, "equity": equity},
        )

    def alert_funding_breakeven(
        self, cumulative_funding: float, breakeven_funding: float, overshoot: float
    ) -> bool:
        """
        Warn when cumulative realised funding has run past the break-even accrual.

        `overshoot` is the fraction over break-even (0.20 == funding is 20% above
        the budget). Throttled by the standard window so a sustained breach pings
        at most hourly rather than every tick.
        """
        return self.send(
            type="funding_breakeven",
            title="⚠️ Realised funding over break-even",
            message=(
                f"Cumulative funding {cumulative_funding:.4f} USDT vs break-even "
                f"{breakeven_funding:.4f} USDT ({overshoot:+.0%} over). The modeled "
                f"edge assumes funding stays at/below break-even — review exposure."
            ),
            level="warning",
            dedup_key="funding_breakeven",
            data={
                "cumulative_funding": cumulative_funding,
                "breakeven_funding": breakeven_funding,
                "overshoot": overshoot,
            },
        )

    def maybe_daily_summary(self, now: datetime, pnl: float, pnl_pct: float, equity: float) -> bool:
        """
        Fire the daily summary once per UTC day, the first time it's called on
        a new date. The live loop calls this every tick; it self-gates on date.
        """
        today = now.astimezone(timezone.utc).date()
        if self._last_summary_day == today:
            return False
        first_run = self._last_summary_day is None
        self._last_summary_day = today
        if first_run:
            # don't emit a summary the very first tick after startup
            return False
        return self.alert_daily_pnl(pnl, pnl_pct, equity)


# ── module-level singleton built from config ───────────────────────────────────
_alerter: Optional[Alerter] = None
_alerter_lock = threading.Lock()


def get_alerter() -> Alerter:
    """Return the process-wide Alerter, constructing it from config on first use."""
    global _alerter
    if _alerter is None:
        with _alerter_lock:
            if _alerter is None:
                _alerter = Alerter(
                    webhook_url=ALERT_WEBHOOK_URL or None,
                    ntfy_topic=NTFY_TOPIC or None,
                )
    return _alerter
