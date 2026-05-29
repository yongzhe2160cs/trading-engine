"""
Alert notifier — posts messages to Telegram.

Configure in .env:
  TELEGRAM_BOT_TOKEN=<your bot token from @BotFather>
  TELEGRAM_CHAT_ID=<your chat or channel id>

If either var is missing, alerts fall back to log.warning (no exception raised).
The bot must have been started by the user before messages can be sent.

Usage:
    from utils.notifier import notify
    notify("🚨 Circuit breaker triggered — daily loss -3.1%", level="critical")
"""
from __future__ import annotations

import os
import threading
from urllib.request import urlopen, Request
from urllib.parse import urlencode
from urllib.error import URLError
import json

from utils.logger import get_logger

log = get_logger("notifier")

_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
_CHAT_ID   = os.getenv("TELEGRAM_CHAT_ID", "")
_ENABLED   = bool(_BOT_TOKEN and _CHAT_ID)

_LEVELS = {
    "info":     "ℹ️",
    "success":  "✅",
    "warning":  "⚠️",
    "critical": "🚨",
    "trade":    "📊",
}


def _send_sync(text: str) -> bool:
    """Blocking Telegram sendMessage call (no external deps)."""
    url = f"https://api.telegram.org/bot{_BOT_TOKEN}/sendMessage"
    payload = json.dumps({
        "chat_id":    _CHAT_ID,
        "text":       text,
        "parse_mode": "HTML",
    }).encode()
    req = Request(url, data=payload, headers={"Content-Type": "application/json"})
    try:
        with urlopen(req, timeout=10) as resp:
            return resp.status == 200
    except (URLError, Exception) as e:
        log.debug(f"Telegram send failed: {e}")
        return False


def notify(
    message: str,
    level: str = "info",
    blocking: bool = False,
) -> None:
    """
    Send an alert.
    If Telegram is not configured, falls back to log.warning.
    Uses a background thread by default so it never blocks the trading loop.
    """
    emoji  = _LEVELS.get(level, "•")
    full   = f"{emoji} <b>Trader Alert</b>\n{message}"

    if not _ENABLED:
        log.warning(f"[ALERT/{level.upper()}] {message}")
        return

    if blocking:
        _send_sync(full)
    else:
        t = threading.Thread(target=_send_sync, args=(full,), daemon=True)
        t.start()


# ── Pre-built alert helpers ───────────────────────────────────────────────────

def alert_circuit_breaker(reason: str, daily_pnl_pct: float) -> None:
    notify(
        f"Circuit breaker triggered!\n"
        f"Reason: {reason}\n"
        f"Daily P&L: {daily_pnl_pct:+.2%}",
        level="critical",
    )


def alert_order_placed(symbol: str, side: str, size: float,
                       entry: float, sl: float, tp: float) -> None:
    rr = abs(tp - entry) / abs(entry - sl) if abs(entry - sl) > 0 else 0
    notify(
        f"Order placed: {symbol}\n"
        f"{side.upper()} {size:.4f} @ {entry:.2f}\n"
        f"SL: {sl:.2f}  TP: {tp:.2f}  R:R={rr:.2f}",
        level="trade",
    )


def alert_order_closed(symbol: str, side: str, pnl: float,
                       pnl_pct: float, reason: str) -> None:
    level = "success" if pnl > 0 else "warning"
    notify(
        f"Position closed: {symbol}\n"
        f"{side.upper()} | PnL: {pnl:+.2f} USDT ({pnl_pct:+.2%})\n"
        f"Reason: {reason}",
        level=level,
    )


def alert_error(context: str, error: str) -> None:
    notify(
        f"Error in {context}:\n<code>{error[:300]}</code>",
        level="critical",
    )
