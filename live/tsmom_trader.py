"""Guarded daily-rebalance executor for the validated TSMOM strategy."""
from __future__ import annotations

from dataclasses import dataclass
import math

from execution.broker import Broker, PositionStatus
from strategy.tsmom import TsmomParams, latest_target_positions


DEPLOY = TsmomParams(lookback=720, vol_window=336, target_vol=0.20,
                     max_leverage=1.0, rebalance=24)


@dataclass
class RebalanceOrder:
    symbol: str
    side: str
    size: float
    target_contracts: float
    current_contracts: float
    reduce_only: bool = False


class TsmomTrader:
    """Diff live contracts against TSMOM targets and optionally submit market orders."""
    def __init__(self, broker: Broker, execute: bool = False):
        self.broker = broker
        self.execute = execute

    def plan(self, data: dict, equity: float) -> list[RebalanceOrder]:
        if not math.isfinite(equity) or equity <= 0:
            raise ValueError("equity must be finite and positive")
        if not data:
            raise ValueError("TSMOM rebalance data must not be empty")
        targets = latest_target_positions(data, DEPLOY)
        capital_per_leg = equity / max(len(targets), 1)
        orders = []
        for data_symbol, target in targets.items():
            symbol = self._exchange_symbol(data_symbol)
            state = self.broker.get_position_state(symbol)
            if state.status == PositionStatus.UNKNOWN:
                raise RuntimeError(f"{symbol}: exchange position state unavailable")
            pos = state.position or {}
            live_size = float(pos.get("contracts", 0) or 0)
            live_side = str(pos.get("side", "")).lower()
            current = -live_size if live_side in {"short", "sell"} else live_size
            if not math.isfinite(current):
                raise ValueError(f"{symbol}: live contracts must be finite")
            price = float(data[data_symbol]["close"].iloc[-1])
            if not math.isfinite(price) or price <= 0:
                raise ValueError(f"{data_symbol}: latest close must be finite and positive")
            desired = capital_per_leg * float(target["position"]) / price
            if not math.isfinite(desired):
                raise ValueError(f"{data_symbol}: target contracts must be finite")
            orders.extend(self._orders_for_target(symbol, current, desired))
        return orders

    def _orders_for_target(self, symbol: str, current: float,
                           desired: float) -> list[RebalanceOrder]:
        """Split flips into a reduce-only close followed by a separate open."""
        orders = []
        opposite_sides = current != 0 and desired != 0 and current * desired < 0
        if opposite_sides:
            self._append_order(orders, symbol, -current, current, desired, True)
            self._append_order(orders, symbol, desired, current, desired, False)
            return orders

        delta = desired - current
        reducing = current != 0 and (desired == 0 or abs(desired) < abs(current))
        self._append_order(orders, symbol, delta, current, desired, reducing)
        return orders

    def _append_order(self, orders: list[RebalanceOrder], symbol: str, delta: float,
                      current: float, desired: float, reduce_only: bool) -> None:
        normalizer = getattr(self.broker, "normalize_amount", None)
        size = float(normalizer(symbol, abs(delta)) if normalizer else abs(delta))
        if not math.isfinite(size) or size < 0:
            raise ValueError(f"{symbol}: normalized order size must be finite and non-negative")
        if size == 0:
            return
        orders.append(RebalanceOrder(
            symbol=symbol, side="buy" if delta > 0 else "sell", size=size,
            target_contracts=desired, current_contracts=current,
            reduce_only=reduce_only,
        ))

    @staticmethod
    def _exchange_symbol(symbol: str) -> str:
        parts = symbol.split("_")
        if len(parts) == 3 and parts[1] == parts[2]:
            return f"{parts[0]}/{parts[1]}:{parts[2]}"
        return symbol

    def rebalance(self, data: dict, equity: float) -> list[RebalanceOrder]:
        orders = self.plan(data, equity)
        if self.execute:
            closing_symbols = {order.symbol for order in orders if order.reduce_only}
            submitted = []
            for order in orders:
                # A flip is intentionally two-phase: submit the reduce-only close
                # now, then rerun after the exchange reports the flat position.
                if order.symbol in closing_symbols and not order.reduce_only:
                    continue
                if not self.broker.place_market_order(
                        order.symbol, order.side, order.size,
                        reduce_only=order.reduce_only):
                    raise RuntimeError(f"{order.symbol}: rebalance order failed")
                submitted.append(order)
            return submitted
        return orders
