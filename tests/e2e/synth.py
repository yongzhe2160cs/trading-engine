"""
Deterministic, network-free building blocks for the E2E suite.

Everything the end-to-end tests need to stand up the full pipeline without an
exchange or the gitignored data dump: a seeded OHLCV factory, CSV writers, and
in-memory broker doubles that mirror the real ``execution.broker`` /
``live.paper`` interfaces.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# Exchange/data symbol naming used across the live + dashboard code paths.
TSMOM_MAJORS = ["BTC_USDT_USDT", "ETH_USDT_USDT", "SOL_USDT_USDT"]


# ── deterministic OHLCV factory ─────────────────────────────────────────────


def make_ohlcv(
    n: int,
    *,
    start: float = 100.0,
    trend: float = 0.0,
    vol: float = 0.01,
    seed: int = 0,
    freq: str = "1h",
    tz: str = "UTC",
    start_ts: str = "2023-01-01",
) -> pd.DataFrame:
    """Build a deterministic OHLCV frame with a controllable drift/vol.

    ``trend`` is the per-bar log-drift and ``vol`` the per-bar log-vol, so a
    positive ``trend`` with modest ``vol`` yields a clean uptrend a momentum
    strategy can ride. Output matches the engine's canonical shape: a tz-aware
    ``DatetimeIndex`` named ``timestamp`` and ``[open, high, low, close, volume]``.
    """
    rng = np.random.default_rng(seed)
    log_ret = trend + vol * rng.standard_normal(n)
    close = start * np.exp(np.cumsum(log_ret))
    candle_range = np.abs(rng.normal(0, vol * 0.5, n))
    high = close * (1 + candle_range)
    low = close * (1 - candle_range)
    open_ = np.roll(close, 1)
    open_[0] = close[0]
    volume = rng.lognormal(10, 0.5, n) * 100

    idx = pd.date_range(start_ts, periods=n, freq=freq, tz=tz)
    idx.name = "timestamp"
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=idx,
    )


def write_ohlcv_csv(df: pd.DataFrame, path: Path) -> Path:
    """Persist an OHLCV frame to the canonical ``*_1h.csv`` layout."""
    path.parent.mkdir(parents=True, exist_ok=True)
    out = df.copy()
    out.index.name = "timestamp"
    out.to_csv(path)
    return path


def exchange_symbol(data_symbol: str) -> str:
    """``BTC_USDT_USDT`` → ``BTC/USDT:USDT`` (mirrors TsmomTrader._exchange_symbol)."""
    parts = data_symbol.split("_")
    if len(parts) == 3 and parts[1] == parts[2]:
        return f"{parts[0]}/{parts[1]}:{parts[2]}"
    return data_symbol


# ── broker doubles ──────────────────────────────────────────────────────────


class FakeBroker:
    """In-memory broker matching the daemon/trader contract.

    Implements ``get_equity``, ``get_position_state``, ``place_market_order`` and
    ``close_position`` against an in-memory position book. ``equity`` is settable
    so a test can drive a synthetic equity path (e.g. force a drawdown breaker).
    Positions are keyed by *exchange* symbol (``BTC/USDT:USDT``).
    """

    def __init__(self, equity: float = 10_000.0, positions: dict | None = None):
        # Lazy import so this module stays importable even if execution.broker
        # pulls heavy deps; pytest always has the project root on sys.path.
        from execution.broker import PositionQuery, PositionStatus

        self._PQ = PositionQuery
        self._PS = PositionStatus
        self._equity = float(equity)
        self._positions = dict(positions or {})
        self.market_orders: list = []
        self.closes: list = []
        self.cancels: list = []

    # -- account ----------------------------------------------------------
    def get_equity(self) -> float:
        return self._equity

    def set_equity(self, equity: float) -> None:
        self._equity = float(equity)

    # -- positions --------------------------------------------------------
    def get_position_state(self, symbol: str):
        pos = self._positions.get(symbol)
        if pos is None:
            return self._PQ(self._PS.CLOSED)
        return self._PQ(self._PS.OPEN, position=pos)

    def get_position(self, symbol: str):
        """ccxt-style position dict (``side``/``contracts``) or None if flat.

        Used by the emergency-close and preflight paths (the daemon path uses
        ``get_position_state`` instead)."""
        pos = self._positions.get(symbol)
        if pos is None:
            return None
        return {"symbol": symbol, "side": pos["side"], "contracts": pos["contracts"]}

    def cancel_all(self, symbol: str):
        """Record a cancel-all request (no resting orders in the double)."""
        self.cancels.append(symbol)
        return True

    def place_market_order(self, symbol: str, side: str, size: float, reduce_only: bool = False):
        self.market_orders.append((symbol, side, size))
        signed = size if side == "buy" else -size
        cur = self._positions.get(symbol, {"contracts": 0.0, "side": "long"})
        cur_signed = cur["contracts"] if cur["side"] == "long" else -cur["contracts"]
        new = cur_signed + signed if not reduce_only else 0.0
        if abs(new) < 1e-9:
            self._positions.pop(symbol, None)
        else:
            self._positions[symbol] = {
                "contracts": abs(new),
                "side": "long" if new > 0 else "short",
            }
        return {"id": "mkt"}

    def close_position(self, symbol: str, side: str, size: float):
        self.closes.append((symbol, side, size))
        self._positions.pop(symbol, None)
        return {"id": "close"}


class UnknownStateBroker(FakeBroker):
    """Broker whose position endpoint is down — every query is UNKNOWN."""

    def get_position_state(self, symbol: str):
        return self._PQ(self._PS.UNKNOWN, error="exchange unreachable")


class FlakyBroker(FakeBroker):
    """Broker that can be 'killed' mid-trade and later recovers.

    While ``down`` is True every order submission raises ``ConnectionError`` —
    simulating the exchange connection dropping in the middle of a rebalance.
    Flip ``down = False`` to bring it back and verify the daemon recovers on the
    next cycle.
    """

    def __init__(self, *a, down: bool = True, **kw):
        super().__init__(*a, **kw)
        self.down = down

    def place_market_order(self, symbol: str, side: str, size: float, reduce_only: bool = False):
        if self.down:
            raise ConnectionError("broker connection dropped mid-trade")
        return super().place_market_order(symbol, side, size, reduce_only)
