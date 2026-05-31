"""
Paper-trading broker.

A drop-in replacement for ``execution.broker.Broker`` that talks to **real**
Bybit public market data (no API keys required) but never places a real order.
Every order, stop move and close is *simulated* against live prices and logged —
with a UTC timestamp — to ``logs/paper_trades.log`` and stdout, so you can watch
exactly what the strategy would have done in real time.

Wire it into the existing live loop (see ``run_paper.py``):

    from live.trader import LiveTrader
    from live.paper import PaperBroker
    LiveTrader(broker=PaperBroker()).run()

Position fills are modelled simply but honestly:
  * entries fill at the price the loop passes (next-candle-open estimate)
  * stop-loss / take-profit fill when live price crosses them (checked on every
    ``get_position`` call, which the loop makes once per symbol per tick)
  * realised PnL accrues to paper equity, which drives subsequent sizing

The price source is injectable (``price_fn``) so the simulation is fully
testable without network access.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from config.settings import LOG_DIR, EXCHANGE_ID
from utils.logger import get_logger

log = get_logger("paper")

PAPER_LOG = LOG_DIR / "paper_trades.log"


@dataclass
class PaperPosition:
    """A simulated open position held by the :class:`PaperBroker`.

    Attributes:
        symbol: Trading symbol.
        side: ``"long"`` or ``"short"``.
        size: Position size in base currency.
        entry: Simulated entry fill price.
        sl: Stop-loss level (may be moved by ``update_stop_loss``).
        tp: Take-profit level.
    """

    symbol: str
    side: str  # "long" | "short"
    size: float
    entry: float
    sl: float
    tp: float


@dataclass
class PaperBroker:
    """A simulated broker that mirrors the :class:`~execution.broker.Broker`
    interface against real public market data but never places a real order.

    Implements the same method surface the live loop calls (``get_equity``,
    ``get_position``, ``place_order``, ``close_position``, ``update_stop_loss``,
    ``cancel_all``, ``fetch_ohlcv``), so it is a drop-in replacement. Every
    would-be action is logged with a UTC timestamp; SL/TP fills are simulated
    when live price crosses them; realised PnL accrues to paper ``equity`` and
    drives subsequent sizing. The price source is injectable (``price_fn``) for
    network-free testing.

    Attributes:
        initial_equity: Starting paper equity in USDT.
        price_fn: Optional ``callable(symbol) -> float | None`` price source;
            when None, falls back to keyless public ccxt tickers.
        testnet: Use testnet public data instead of mainnet.
        log_file: Override path for the trade log (defaults to paper_trades.log).
        notify: Optional notifier hook.
    """

    initial_equity: float = 10_000.0
    price_fn: object = None  # callable(symbol) -> float|None; None → public ccxt
    testnet: bool = False  # public data: mainnet by default for realism
    log_file: object = None
    notify: object = None

    equity: float = field(init=False)
    realized_pnl: float = field(init=False, default=0.0)
    positions: dict = field(init=False, default_factory=dict)
    fills: list = field(init=False, default_factory=list)
    _exchange: object = field(init=False, default=None)

    def __post_init__(self):
        self.equity = self.initial_equity
        self.log_file = Path(self.log_file) if self.log_file is not None else PAPER_LOG
        self._log(
            f"PaperBroker initialised | starting equity {self.equity:.2f} USDT | "
            f"data={'testnet' if self.testnet else 'mainnet'}-public"
        )

    # ── logging ─────────────────────────────────────────────────────────

    def _log(self, message: str) -> None:
        ts = datetime.now(timezone.utc).isoformat()
        line = f"[{ts}] {message}"
        log.info(f"[magenta][PAPER][/magenta] {message}")
        try:
            self.log_file.parent.mkdir(parents=True, exist_ok=True)
            with self.log_file.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        except Exception as e:  # pragma: no cover - defensive
            log.error(f"paper log write failed: {e}")

    # ── public price source ─────────────────────────────────────────────

    def _public_exchange(self):
        if self._exchange is None:
            import ccxt

            self._exchange = getattr(ccxt, EXCHANGE_ID)(
                {
                    "enableRateLimit": True,
                    "options": {"defaultType": "linear"},
                }
            )
            if self.testnet:
                self._exchange.set_sandbox_mode(True)
        return self._exchange

    def _price(self, symbol: str) -> float | None:
        if self.price_fn is not None:
            return self.price_fn(symbol)
        try:
            return float(self._public_exchange().fetch_ticker(symbol)["last"])
        except Exception as e:
            log.warning(f"paper price fetch failed {symbol}: {e}")
            return None

    # ── Broker interface ────────────────────────────────────────────────

    def get_equity(self) -> float:
        """Return current simulated equity (initial + realised PnL)."""
        return self.equity

    def _close_fill(self, pos: PaperPosition, exit_price: float, reason: str) -> None:
        direction = 1 if pos.side == "long" else -1
        pnl = direction * (exit_price - pos.entry) * pos.size
        self.realized_pnl += pnl
        self.equity += pnl
        self.fills.append(
            {
                "symbol": pos.symbol,
                "side": pos.side,
                "size": pos.size,
                "entry": pos.entry,
                "exit": exit_price,
                "pnl": pnl,
                "reason": reason,
            }
        )
        self._log(
            f"WOULD CLOSE {pos.symbol} {pos.side} {pos.size} @ {exit_price:.4f} "
            f"({reason}) | PnL {pnl:+.2f} | equity {self.equity:.2f}"
        )
        self.positions.pop(pos.symbol, None)

    def get_position(self, symbol: str) -> dict | None:
        """
        Return a ccxt-like position dict, or None if flat. Before reporting, the
        live price is checked against SL/TP — if crossed, the position is closed
        (simulated) and None is returned, mirroring an exchange-side SL/TP fill.
        """
        pos = self.positions.get(symbol)
        if pos is None:
            return None

        price = self._price(symbol)
        if price is not None:
            if pos.side == "long":
                if pos.sl and price <= pos.sl:
                    self._close_fill(pos, pos.sl, "stop-loss")
                    return None
                if pos.tp and price >= pos.tp:
                    self._close_fill(pos, pos.tp, "take-profit")
                    return None
            else:  # short
                if pos.sl and price >= pos.sl:
                    self._close_fill(pos, pos.sl, "stop-loss")
                    return None
                if pos.tp and price <= pos.tp:
                    self._close_fill(pos, pos.tp, "take-profit")
                    return None

        return {
            "symbol": symbol,
            "contracts": pos.size,
            "side": pos.side,
            "entryPrice": pos.entry,
            "stopLossPrice": pos.sl,
            "takeProfitPrice": pos.tp,
            "info": {"paper": True},
        }

    def place_order(
        self, symbol, side, size, sl_price, tp_price, order_type="limit", limit_price=None, **kw
    ) -> dict | None:
        """Simulate an entry order, recording a :class:`PaperPosition`.

        The entry fills at ``limit_price`` if given, else the current live price.
        Logs the would-be entry and returns a ccxt-like order dict (or None if no
        price is available). No real order is sent.
        """
        entry = limit_price if limit_price is not None else self._price(symbol)
        if entry is None:
            self._log(f"WOULD ENTER {symbol} {side} {size} — but no price available; skipped")
            return None
        pos_side = "long" if side == "buy" else "short"
        self.positions[symbol] = PaperPosition(
            symbol=symbol,
            side=pos_side,
            size=size,
            entry=float(entry),
            sl=float(sl_price),
            tp=float(tp_price),
        )
        rr = abs(tp_price - entry) / abs(entry - sl_price) if abs(entry - sl_price) > 0 else 0
        self._log(
            f"WOULD ENTER {symbol} {pos_side.upper()} {size} @ {entry:.4f} | "
            f"SL {sl_price:.4f} TP {tp_price:.4f} R:R={rr:.2f}"
        )
        return {
            "id": f"PAPER-{len(self.fills) + len(self.positions)}",
            "symbol": symbol,
            "side": side,
            "amount": size,
            "price": entry,
        }

    def close_position(self, symbol, side, size) -> dict | None:
        """Simulate a market close at the live price (signal/manual exit).

        Returns a stub order dict, or None if the symbol is flat.
        """
        pos = self.positions.get(symbol)
        if pos is None:
            return None
        price = self._price(symbol) or pos.entry
        self._close_fill(pos, price, "signal/manual")
        return {"id": "PAPER-CLOSE", "symbol": symbol}

    def update_stop_loss(self, symbol, sl_price) -> bool:
        """Move the simulated stop on an open position. True if a position exists."""
        pos = self.positions.get(symbol)
        if pos is None:
            return False
        old = pos.sl
        pos.sl = float(sl_price)
        self._log(f"WOULD MOVE SL {symbol}: {old:.4f} → {sl_price:.4f}")
        return True

    def cancel_all(self, symbol) -> None:
        """Log the (no-op) cancellation of resting orders for *symbol*."""
        self._log(f"WOULD CANCEL all resting orders for {symbol}")

    def fetch_ohlcv(self, symbol: str, timeframe: str, limit: int = 300) -> list:
        """Fetch real public OHLCV candles (the simulation uses live data)."""
        return self._public_exchange().fetch_ohlcv(symbol, timeframe, limit=limit)
