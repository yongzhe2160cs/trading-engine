"""Guarded daily-rebalance executor for the validated TSMOM strategy."""

from __future__ import annotations

from dataclasses import dataclass

from execution.broker import Broker, PositionStatus
from strategy.tsmom import TsmomParams, latest_target_positions

DEPLOY = TsmomParams(lookback=720, vol_window=336, target_vol=0.20, max_leverage=1.0, rebalance=24)


@dataclass
class RebalanceOrder:
    symbol: str
    side: str
    size: float
    target_contracts: float
    current_contracts: float


class TsmomTrader:
    """Diff live contracts against TSMOM targets and optionally submit market orders."""

    def __init__(self, broker: Broker, execute: bool = False, params: TsmomParams = DEPLOY):
        self.broker = broker
        self.execute = execute
        self.params = params

    def target_book(self, data: dict, equity: float) -> dict[str, float]:
        """Desired signed contracts per exchange symbol — the *full* target book.

        Unlike :meth:`plan` (which only emits the orders needed to move from the
        current to the target book), this returns every targeted symbol's desired
        holding, including those already on target. The daemon persists this as the
        authoritative book so a restart knows what it intends to hold.
        """
        targets = latest_target_positions(data, self.params)
        capital_per_leg = equity / max(len(targets), 1)
        book: dict[str, float] = {}
        for data_symbol, target in targets.items():
            symbol = self._exchange_symbol(data_symbol)
            price = float(data[data_symbol]["close"].iloc[-1])
            book[symbol] = capital_per_leg * float(target["position"]) / price
        return book

    def plan(self, data: dict, equity: float) -> list[RebalanceOrder]:
        targets = latest_target_positions(data, self.params)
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
            price = float(data[data_symbol]["close"].iloc[-1])
            desired = capital_per_leg * float(target["position"]) / price
            delta = desired - current
            if abs(delta) < 0.0001:
                continue
            orders.append(
                RebalanceOrder(
                    symbol=symbol,
                    side="buy" if delta > 0 else "sell",
                    size=abs(delta),
                    target_contracts=desired,
                    current_contracts=current,
                )
            )
        return orders

    @staticmethod
    def _exchange_symbol(symbol: str) -> str:
        parts = symbol.split("_")
        if len(parts) == 3 and parts[1] == parts[2]:
            return f"{parts[0]}/{parts[1]}:{parts[2]}"
        return symbol

    def rebalance(self, data: dict, equity: float) -> list[RebalanceOrder]:
        orders = self.plan(data, equity)
        if self.execute:
            for order in orders:
                if not self.broker.place_market_order(order.symbol, order.side, order.size):
                    raise RuntimeError(f"{order.symbol}: rebalance order failed")
        return orders
