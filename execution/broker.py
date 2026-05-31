"""
Bybit order execution via CCXT.
Handles limit/market orders, SL/TP placement, position queries.

ccxt is imported lazily (inside make_exchange) so this module — and the live
trader that imports it — can be imported and unit-tested with a mock broker
in environments where ccxt is not installed.
"""
from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
import math
import config.settings as settings
from utils.logger import get_logger

log = get_logger("broker")


class PositionStatus(str, Enum):
    OPEN = "open"
    CLOSED = "closed"
    UNKNOWN = "unknown"


@dataclass
class PositionQuery:
    status: PositionStatus
    position: dict | None = None
    error: str | None = None


def make_exchange(testnet: bool | None = None):
    import ccxt
    if testnet is None:
        testnet = settings.TESTNET
    ex = getattr(ccxt, settings.EXCHANGE_ID)({
        "apiKey": settings.API_KEY,
        "secret": settings.API_SECRET,
        "enableRateLimit": True,
        "options": {"defaultType": "linear"},
    })
    if testnet:
        ex.set_sandbox_mode(True)
        log.info("[yellow]Using Bybit TESTNET[/yellow]")
    return ex


class Broker:
    def __init__(self, testnet: bool | None = None):
        self.ex = make_exchange(testnet)
        self._load_markets()

    def _load_markets(self):
        self.ex.load_markets()

    def normalize_amount(self, symbol: str, size: float) -> float:
        """Round an order amount with exchange metadata and reject dust orders."""
        if not isinstance(size, (int, float)) or isinstance(size, bool) \
                or not math.isfinite(size) or size <= 0:
            return 0.0
        try:
            amount = float(self.ex.amount_to_precision(symbol, size))
            market = self.ex.market(symbol)
            min_amount = float(((market.get("limits") or {}).get("amount") or {}).get("min") or 0)
        except (AttributeError, TypeError, ValueError):
            return 0.0
        if not math.isfinite(amount) or not math.isfinite(min_amount) or min_amount < 0:
            return 0.0
        return amount if amount > 0 and amount >= min_amount else 0.0

    def normalize_price(self, symbol: str, price: float) -> str:
        """Format an order price using exchange tick-size metadata."""
        if not isinstance(price, (int, float)) or isinstance(price, bool) \
                or not math.isfinite(price) or price <= 0:
            raise ValueError(f"Invalid price {price} for {symbol}")
        formatted = str(self.ex.price_to_precision(symbol, price))
        normalized = float(formatted)
        if not math.isfinite(normalized) or normalized <= 0:
            raise ValueError(f"Exchange returned invalid price {formatted} for {symbol}")
        return formatted

    # ------------------------------------------------------------------

    def get_equity(self) -> float:
        """Return total USDT balance (wallet + unrealised PnL)."""
        try:
            bal = self.ex.fetch_balance(params={"type": "unified"})
            equity = float(bal["USDT"]["total"] or 0)
            return equity if math.isfinite(equity) and equity > 0 else 0.0
        except Exception as e:
            log.error(f"get_equity failed: {e}")
            return 0.0

    def get_position_state(self, symbol: str) -> PositionQuery:
        """Return an explicit position state. API errors are never treated as flat."""
        try:
            positions = self.ex.fetch_positions([symbol])
            for pos in positions:
                contracts = float(pos.get("contracts", 0) or 0)
                if not math.isfinite(contracts) or contracts < 0:
                    raise ValueError(f"invalid contracts {contracts}")
                if contracts == 0:
                    continue
                side = str(pos.get("side", "")).lower()
                if side not in {"long", "short", "buy", "sell"}:
                    raise ValueError(f"invalid position side {side!r}")
                for field in ("entryPrice", "average"):
                    entry = pos.get(field)
                    if entry is not None and (
                            not math.isfinite(float(entry)) or float(entry) <= 0):
                        raise ValueError(f"invalid {field} {entry}")
                return PositionQuery(PositionStatus.OPEN, position=pos)
        except Exception as e:
            log.error(f"get_position {symbol}: {e}")
            return PositionQuery(PositionStatus.UNKNOWN, error=str(e))
        return PositionQuery(PositionStatus.CLOSED)

    def get_position(self, symbol: str) -> dict | None:
        """Compatibility helper. Prefer get_position_state for trading decisions."""
        result = self.get_position_state(symbol)
        return result.position if result.status == PositionStatus.OPEN else None

    def fetch_order(self, order_id: str, symbol: str) -> dict | None:
        try:
            return self.ex.fetch_order(order_id, symbol)
        except Exception as e:
            log.warning(f"fetch_order {order_id} {symbol}: {e}")
            return None

    def cancel_order(self, order_id: str, symbol: str) -> bool:
        try:
            self.ex.cancel_order(order_id, symbol)
            return True
        except Exception as e:
            log.warning(f"cancel_order {order_id} {symbol}: {e}")
            return False

    def place_order(
        self,
        symbol: str,
        side: str,          # "buy" | "sell"
        size: float,
        sl_price: float,
        tp_price: float,
        order_type: str | None = None,
        limit_price: float = None,
    ) -> dict | None:
        """
        Place an entry order with attached SL and TP.
        Bybit supports SL/TP in the same order via params.
        """
        try:
            order_type = order_type or settings.ORDER_TYPE
            if side not in {"buy", "sell"}:
                raise ValueError(f"Invalid entry side {side!r}")
            if order_type not in {"limit", "market"}:
                raise ValueError(f"Invalid order type {order_type!r}")
            if order_type == "limit" and limit_price is None:
                raise ValueError("Limit orders require a limit price")
            amount = self.normalize_amount(symbol, size)
            if amount <= 0:
                log.warning(f"place_order skipped dust amount {size} {symbol}")
                return None
            params = {
                "stopLoss":   self.normalize_price(symbol, sl_price),
                "takeProfit": self.normalize_price(symbol, tp_price),
                "timeInForce": "GoodTillCancel",
                "reduceOnly": False,
            }
            price = self.normalize_price(symbol, limit_price) \
                if order_type == "limit" and limit_price is not None else None
            order = self.ex.create_order(
                symbol    = symbol,
                type      = order_type,
                side      = side,
                amount    = amount,
                price     = price,
                params    = params,
            )
            log.info(f"[green]Order placed: {side} {size:.4f} {symbol} "
                     f"| SL {sl_price:.4f} | TP {tp_price:.4f} | id {order['id']}[/green]")
            return order
        except Exception as e:
            log.error(f"place_order failed {symbol}: {e}")
            return None

    def cancel_all(self, symbol: str):
        try:
            self.ex.cancel_all_orders(symbol)
            log.info(f"Cancelled all orders for {symbol}")
        except Exception as e:
            log.warning(f"cancel_all {symbol}: {e}")

    def close_position(self, symbol: str, side: str, size: float) -> dict | None:
        """Market close an open position."""
        try:
            if side not in {"long", "short"}:
                raise ValueError(f"Invalid position side {side!r}")
            close_side = "sell" if side == "long" else "buy"
            amount = self.normalize_amount(symbol, size)
            if amount <= 0:
                log.warning(f"close_position skipped dust amount {size} {symbol}")
                return None
            order = self.ex.create_order(
                symbol  = symbol,
                type    = "market",
                side    = close_side,
                amount  = amount,
                params  = {"reduceOnly": True},
            )
            log.info(f"[cyan]Closed {symbol} {side} {size:.4f}[/cyan]")
            return order
        except Exception as e:
            log.error(f"close_position {symbol}: {e}")
            return None

    def place_market_order(self, symbol: str, side: str, size: float,
                           reduce_only: bool = False) -> dict | None:
        """Place a plain market order, used by continuous target rebalancers."""
        try:
            if side not in {"buy", "sell"}:
                raise ValueError(f"Invalid market order side {side!r}")
            if not isinstance(reduce_only, bool):
                raise ValueError("reduce_only must be a boolean")
            amount = self.normalize_amount(symbol, size)
            if amount <= 0:
                log.info(f"place_market_order skipped dust amount {size} {symbol}")
                return None
            return self.ex.create_order(
                symbol=symbol, type="market", side=side, amount=amount,
                params={"reduceOnly": reduce_only},
            )
        except Exception as e:
            log.error(f"place_market_order failed {symbol}: {e}")
            return None

    def update_stop_loss(self, symbol: str, sl_price: float) -> bool:
        """
        Move the stop-loss on an open Bybit position (trading stop).
        Uses Bybit's /v5/position/trading-stop endpoint via CCXT private call.
        """
        raw_symbol = symbol.replace("/", "").replace(":USDT", "")
        try:
            self.ex.private_post_v5_position_trading_stop({
                "category": "linear",
                "symbol":   raw_symbol,
                "stopLoss": self.normalize_price(symbol, sl_price),
            })
            log.debug(f"SL updated {symbol} → {sl_price:.4f}")
            return True
        except Exception as e:
            log.warning(f"update_stop_loss {symbol}: {e}")
            return False

    def fetch_ohlcv(self, symbol: str, timeframe: str, limit: int = 300) -> list:
        return self.ex.fetch_ohlcv(symbol, timeframe, limit=limit)
