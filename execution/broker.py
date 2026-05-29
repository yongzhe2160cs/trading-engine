"""
Bybit order execution via CCXT.
Handles limit/market orders, SL/TP placement, position queries.

ccxt is imported lazily (inside make_exchange) so this module — and the live
trader that imports it — can be imported and unit-tested with a mock broker
in environments where ccxt is not installed.
"""
from __future__ import annotations
import time
from config.settings import (
    EXCHANGE_ID, API_KEY, API_SECRET, TESTNET, ORDER_TYPE
)
from utils.logger import get_logger

log = get_logger("broker")


def make_exchange(testnet: bool = TESTNET):
    import ccxt
    ex = getattr(ccxt, EXCHANGE_ID)({
        "apiKey": API_KEY,
        "secret": API_SECRET,
        "enableRateLimit": True,
        "options": {"defaultType": "linear"},
    })
    if testnet:
        ex.set_sandbox_mode(True)
        log.info("[yellow]Using Bybit TESTNET[/yellow]")
    return ex


class Broker:
    def __init__(self, testnet: bool = TESTNET):
        self.ex = make_exchange(testnet)
        self._load_markets()

    def _load_markets(self):
        self.ex.load_markets()

    # ------------------------------------------------------------------

    def get_equity(self) -> float:
        """Return total USDT balance (wallet + unrealised PnL)."""
        try:
            bal = self.ex.fetch_balance(params={"type": "unified"})
            return float(bal["USDT"]["total"] or 0)
        except Exception as e:
            log.error(f"get_equity failed: {e}")
            return 0.0

    def get_position(self, symbol: str) -> dict | None:
        """Return open position for *symbol*, or None."""
        try:
            positions = self.ex.fetch_positions([symbol])
            for pos in positions:
                if pos["contracts"] and float(pos["contracts"]) > 0:
                    return pos
        except Exception as e:
            log.error(f"get_position {symbol}: {e}")
        return None

    def place_order(
        self,
        symbol: str,
        side: str,          # "buy" | "sell"
        size: float,
        sl_price: float,
        tp_price: float,
        order_type: str = ORDER_TYPE,
        limit_price: float = None,
    ) -> dict | None:
        """
        Place an entry order with attached SL and TP.
        Bybit supports SL/TP in the same order via params.
        """
        params = {
            "stopLoss":   str(round(sl_price, 4)),
            "takeProfit": str(round(tp_price, 4)),
            "timeInForce": "GoodTillCancel",
            "reduceOnly": False,
        }
        price = limit_price if order_type == "limit" else None

        try:
            order = self.ex.create_order(
                symbol    = symbol,
                type      = order_type,
                side      = side,
                amount    = round(size, 4),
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
        close_side = "sell" if side == "long" else "buy"
        try:
            order = self.ex.create_order(
                symbol  = symbol,
                type    = "market",
                side    = close_side,
                amount  = round(size, 4),
                params  = {"reduceOnly": True},
            )
            log.info(f"[cyan]Closed {symbol} {side} {size:.4f}[/cyan]")
            return order
        except Exception as e:
            log.error(f"close_position {symbol}: {e}")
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
                "stopLoss": str(round(sl_price, 4)),
            })
            log.debug(f"SL updated {symbol} → {sl_price:.4f}")
            return True
        except Exception as e:
            log.warning(f"update_stop_loss {symbol}: {e}")
            return False

    def fetch_ohlcv(self, symbol: str, timeframe: str, limit: int = 300) -> list:
        return self.ex.fetch_ohlcv(symbol, timeframe, limit=limit)
