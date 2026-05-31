"""
Bybit order execution via CCXT.
Handles limit/market orders, SL/TP placement, position queries.

ccxt is imported lazily (inside make_exchange) so this module — and the live
trader that imports it — can be imported and unit-tested with a mock broker
in environments where ccxt is not installed.
"""

from __future__ import annotations
import time
from dataclasses import dataclass
from enum import Enum
from typing import Callable, TypeVar
from config.settings import EXCHANGE_ID, API_KEY, API_SECRET, TESTNET, ORDER_TYPE
from live.resilience import retry_call
from utils.logger import get_logger

log = get_logger("broker")

T = TypeVar("T")

# Class names (anywhere in the exception's MRO) we treat as *transient* — a
# network blip, a momentary 5xx, a rate-limit, exchange maintenance. Every ccxt
# transport error subclasses ``NetworkError``; RateLimitExceeded / DDoSProtection
# / ExchangeNotAvailable / RequestTimeout all live under it, and socket-level
# failures surface as the OSError family. Matching on names (not imported types)
# keeps this module importable without ccxt installed (mock-broker unit tests).
#
# Deliberately EXCLUDED: AuthenticationError, PermissionDenied, InsufficientFunds,
# InvalidOrder, BadSymbol, generic ExchangeError — these are deterministic and a
# retry only wastes attempts (and, for writes, risks acting twice). They fail
# fast, hit the caller's try/except, and degrade to the safe default.
_TRANSIENT_ERROR_NAMES = frozenset(
    {
        "NetworkError",
        "RequestTimeout",
        "ExchangeNotAvailable",
        "DDoSProtection",
        "RateLimitExceeded",
        "OnMaintenance",
        "ConnectionError",
        "ConnectionResetError",
        "TimeoutError",
        "OSError",
    }
)


def _is_transient_error(exc: BaseException) -> bool:
    """True if *exc* (by class-MRO name) is a retryable transient transport error.

    Conservative: only known network/availability/rate-limit/socket classes are
    retried. Anything else (auth, bad request, insufficient funds, a generic
    ExchangeError) returns False so it propagates immediately without burning the
    remaining attempts — fast failure for deterministic errors."""
    return any(c.__name__ in _TRANSIENT_ERROR_NAMES for c in type(exc).__mro__)


class PositionStatus(str, Enum):
    """Explicit outcome of a position query.

    ``UNKNOWN`` is distinct from ``CLOSED`` on purpose: an API error must never
    be mistaken for "flat", or the trader could re-open a position it already
    holds. Callers branch on this rather than on a nullable position dict.
    """

    OPEN = "open"
    CLOSED = "closed"
    UNKNOWN = "unknown"


@dataclass
class PositionQuery:
    """Result of :meth:`Broker.get_position_state`.

    Attributes:
        status: OPEN / CLOSED / UNKNOWN (see :class:`PositionStatus`).
        position: The raw ccxt position dict when OPEN, else None.
        error: The exception text when status is UNKNOWN, else None.
    """

    status: PositionStatus
    position: dict | None = None
    error: str | None = None


def make_exchange(testnet: bool = TESTNET):
    """Build a configured ccxt exchange client for linear USDT perps.

    ccxt is imported here (lazily) so importing this module — and the live
    trader that depends on it — does not require ccxt to be installed.

    Args:
        testnet: When True, enable sandbox mode (Bybit testnet).

    Returns:
        A ccxt exchange instance authenticated from the configured API keys.
    """
    import ccxt

    ex = getattr(ccxt, EXCHANGE_ID)(
        {
            "apiKey": API_KEY,
            "secret": API_SECRET,
            "enableRateLimit": True,
            "options": {"defaultType": "linear"},
        }
    )
    if testnet:
        ex.set_sandbox_mode(True)
        log.info("[yellow]Using Bybit TESTNET[/yellow]")
    return ex


class Broker:
    """Thin wrapper over a ccxt Bybit client for order placement and queries.

    Exposes the order/position primitives the live trader and the TSMOM
    rebalancer need (limit/market entries with attached SL/TP, market closes,
    trailing-stop updates, position and funding queries). Every exchange call is
    wrapped so a transient API failure degrades gracefully (logged + safe
    default) rather than crashing the loop — except position state, which
    surfaces UNKNOWN so an error is never read as flat.

    Idempotent *reads* (balance, positions, orders, ticker, OHLCV, server time)
    are additionally routed through bounded retry-on-transient (see
    :meth:`_retry_read`) so a single network blip is ridden out before the safe
    default kicks in. Order placement / cancellation are intentionally NOT
    retried at this layer — they are not idempotent and a blind retry risks
    double-filling.
    """

    def __init__(
        self,
        testnet: bool = TESTNET,
        *,
        retry_attempts: int = 3,
        retry_base_delay: float = 0.5,
        retry_max_delay: float = 4.0,
        sleep_fn: Callable[[float], None] = time.sleep,
    ):
        """Connect to the exchange and load market metadata.

        Args:
            testnet: When True, use the Bybit testnet sandbox.
            retry_attempts: total tries for an idempotent *read* call before it
                gives up to the caller's safe-default path (``1`` disables retry).
            retry_base_delay / retry_max_delay: exponential-backoff bounds (seconds)
                between read retries.
            sleep_fn: injectable sleep (tests pass a no-op recorder).
        """
        self.ex = make_exchange(testnet)
        self._retry_attempts = max(1, int(retry_attempts))
        self._retry_base_delay = retry_base_delay
        self._retry_max_delay = retry_max_delay
        self._sleep_fn = sleep_fn
        self._load_markets()

    def _load_markets(self):
        self._retry_read(self.ex.load_markets, label="load_markets")

    def _retry_read(self, fn: Callable[[], T], *, label: str) -> T:
        """Call an *idempotent* exchange read through bounded retry-on-transient.

        Rides out a momentary timeout / 5xx / rate-limit so a single network blip
        does not collapse a tick into a safe default (equity 0, position UNKNOWN,
        an OHLCV crash). The last error re-raises after the final attempt, so the
        caller's existing try/except still owns the hard-failure degradation.

        Use ONLY for reads. Order placement / cancellation are not idempotent —
        retrying them risks double-fills — so those calls are never routed here.

        Reads its config via ``getattr`` so a Broker built through ``__new__``
        (test doubles that skip ``__init__``) degrades to a single attempt with
        no sleep — i.e. exactly the pre-retry behaviour — instead of erroring on a
        missing attribute.
        """
        return retry_call(
            fn,
            attempts=getattr(self, "_retry_attempts", 1),
            base_delay=getattr(self, "_retry_base_delay", 0.5),
            max_delay=getattr(self, "_retry_max_delay", 4.0),
            retry_on=_is_transient_error,
            sleep_fn=getattr(self, "_sleep_fn", time.sleep),
            label=label,
        )

    # ------------------------------------------------------------------

    def get_equity(self) -> float:
        """Return total USDT balance (wallet + unrealised PnL)."""
        try:
            bal = self._retry_read(
                lambda: self.ex.fetch_balance(params={"type": "unified"}),
                label="get_equity",
            )
            return float(bal["USDT"]["total"] or 0)
        except Exception as e:
            log.error(f"get_equity failed: {e}")
            return 0.0

    def fetch_funding_paid(self, symbol: str, since_ms: int | None = None) -> float:
        """
        Total realised funding (USDT) settled on *symbol* since ``since_ms``.

        Sign convention: a *positive* return means funding the account **paid
        out** (a holding cost), matching how live/metrics.py accrues it against
        break-even. Bybit reports funding as a signed cash-flow ("amount") that
        is negative when the trader pays, so we flip the sign. Best-effort —
        returns 0.0 if the exchange call fails or reports nothing.
        """
        try:
            history = self._retry_read(
                lambda: self.ex.fetch_funding_history(symbol, since=since_ms),
                label="fetch_funding_paid",
            )
        except Exception as e:
            log.warning(f"fetch_funding_paid {symbol}: {e}")
            return 0.0
        paid = 0.0
        for entry in history or []:
            amount = entry.get("amount")
            if amount is None:
                info = entry.get("info") or {}
                amount = info.get("funding") or info.get("execFee") or 0
            try:
                paid += -float(amount)  # account-paid funding is positive
            except (TypeError, ValueError):
                continue
        return paid

    def get_position_state(self, symbol: str) -> PositionQuery:
        """Return an explicit position state. API errors are never treated as flat."""
        try:
            positions = self._retry_read(
                lambda: self.ex.fetch_positions([symbol]),
                label="get_position_state",
            )
            for pos in positions:
                if pos["contracts"] and float(pos["contracts"]) > 0:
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
        """Fetch a single order by id. Returns None on any API failure.

        Args:
            order_id: Exchange order id.
            symbol: Trading symbol the order belongs to.

        Returns:
            The ccxt order dict, or None if the lookup failed.
        """
        try:
            return self._retry_read(
                lambda: self.ex.fetch_order(order_id, symbol), label="fetch_order"
            )
        except Exception as e:
            log.warning(f"fetch_order {order_id} {symbol}: {e}")
            return None

    def place_order(
        self,
        symbol: str,
        side: str,  # "buy" | "sell"
        size: float,
        sl_price: float,
        tp_price: float,
        order_type: str = ORDER_TYPE,
        limit_price: float = None,
        post_only: bool = False,
    ) -> dict | None:
        """
        Place an entry order with attached SL and TP.
        Bybit supports SL/TP in the same order via params.

        post_only : if True, submit a maker-only (PostOnly) limit order. Bybit
        will reject — not fill as taker — an order that would cross the spread,
        so a post-only order either rests as a maker or is cancelled by the
        exchange. Requires order_type="limit" and a limit_price. Use this to
        capture the maker fee/rebate; pair it with PostOnlyExecutor to fall back
        to a market order when the passive order doesn't fill in time.
        """
        params = {
            "stopLoss": str(round(sl_price, 4)),
            "takeProfit": str(round(tp_price, 4)),
            "timeInForce": "GoodTillCancel",
            "reduceOnly": False,
        }
        if post_only:
            if order_type != "limit" or limit_price is None:
                log.error(f"post_only requires a limit order + price ({symbol}) — skipping")
                return None
            # PostOnly = maker-only: exchange cancels rather than crossing as taker.
            params["timeInForce"] = "PostOnly"
        price = limit_price if order_type == "limit" else None

        try:
            order = self.ex.create_order(
                symbol=symbol,
                type=order_type,
                side=side,
                amount=round(size, 4),
                price=price,
                params=params,
            )
            tif = params["timeInForce"]
            log.info(
                f"[green]Order placed ({tif}): {side} {size:.4f} {symbol} "
                f"| SL {sl_price:.4f} | TP {tp_price:.4f} | id {order['id']}[/green]"
            )
            return order
        except Exception as e:
            log.error(f"place_order failed {symbol}: {e}")
            return None

    def get_order(self, symbol: str, order_id: str) -> dict | None:
        """Fetch a single order by id (status/filled amount). None on failure."""
        try:
            return self._retry_read(
                lambda: self.ex.fetch_order(order_id, symbol), label="get_order"
            )
        except Exception as e:
            log.warning(f"get_order {symbol} {order_id}: {e}")
            return None

    def order_filled(self, symbol: str, order: dict) -> bool:
        """True if *order* has fully filled. Re-queries the exchange for the
        authoritative status; falls back to the order's own 'status'/'filled'."""
        if not order or "id" not in order:
            return False
        latest = self.get_order(symbol, order["id"]) or order
        status = (latest.get("status") or "").lower()
        if status == "closed":
            return True
        filled = latest.get("filled") or 0
        amount = latest.get("amount") or 0
        return bool(amount) and filled >= amount - 1e-12

    def cancel_order(self, symbol: str, order_id: str) -> bool:
        """Cancel a resting order by id. True on success."""
        try:
            self.ex.cancel_order(order_id, symbol)
            log.info(f"Cancelled order {order_id} for {symbol}")
            return True
        except Exception as e:
            log.warning(f"cancel_order {symbol} {order_id}: {e}")
            return False

    def cancel_all(self, symbol: str):
        """Cancel every resting order for *symbol*. Failures are logged, not raised.

        Args:
            symbol: Trading symbol whose open orders should be cancelled.
        """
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
                symbol=symbol,
                type="market",
                side=close_side,
                amount=round(size, 4),
                params={"reduceOnly": True},
            )
            log.info(f"[cyan]Closed {symbol} {side} {size:.4f}[/cyan]")
            return order
        except Exception as e:
            log.error(f"close_position {symbol}: {e}")
            return None

    def place_market_order(
        self, symbol: str, side: str, size: float, reduce_only: bool = False
    ) -> dict | None:
        """Place a plain market order, used by continuous target rebalancers."""
        try:
            return self.ex.create_order(
                symbol=symbol,
                type="market",
                side=side,
                amount=round(size, 4),
                params={"reduceOnly": reduce_only},
            )
        except Exception as e:
            log.error(f"place_market_order failed {symbol}: {e}")
            return None

    def best_quote(self, symbol: str) -> tuple[float, float] | None:
        """Top-of-book ``(bid, ask)`` for *symbol*, or ``None`` if unavailable.

        Used by maker-first executors to price a passive (PostOnly) limit on the
        near side of the book. Best-effort — any exchange error returns ``None``
        so the caller can fall back to a market order rather than guess a price.
        """
        try:
            t = self._retry_read(
                lambda: self.ex.fetch_ticker(symbol), label="best_quote"
            )
        except Exception as e:
            log.warning(f"best_quote {symbol}: {e}")
            return None
        bid, ask = t.get("bid"), t.get("ask")
        if not bid or not ask:
            return None
        return float(bid), float(ask)

    def place_limit_order(
        self,
        symbol: str,
        side: str,
        size: float,
        price: float,
        post_only: bool = False,
        reduce_only: bool = False,
    ) -> dict | None:
        """Place a bare limit order (no attached SL/TP) for target rebalancers.

        Unlike :meth:`place_order` (which always attaches stop-loss/take-profit
        for the entry/exit trader), this is the limit-order analogue of
        :meth:`place_market_order`: a continuous rebalancer diffs to a target and
        does not carry per-trade stops. Set ``post_only=True`` to rest as a maker
        only — Bybit cancels rather than crossing the spread as a taker.
        """
        params = {"reduceOnly": reduce_only}
        if post_only:
            params["timeInForce"] = "PostOnly"
        try:
            order = self.ex.create_order(
                symbol=symbol,
                type="limit",
                side=side,
                amount=round(size, 4),
                price=price,
                params=params,
            )
            tif = params.get("timeInForce", "GoodTillCancel")
            log.info(
                f"[green]Limit order ({tif}): {side} {size:.4f} {symbol} "
                f"@ {price} | id {order['id']}[/green]"
            )
            return order
        except Exception as e:
            log.error(f"place_limit_order failed {symbol}: {e}")
            return None

    def filled_amount(self, symbol: str, order: dict) -> float:
        """Authoritative filled base amount for *order* (re-queries the exchange).

        Returns 0.0 on a missing/unknown order. Used after cancelling a resting
        maker order to learn how much of it filled before cancellation, so the
        executor can re-quote only the unfilled remainder.
        """
        if not order or "id" not in order:
            return 0.0
        latest = self.get_order(symbol, order["id"]) or order
        try:
            return float(latest.get("filled") or 0.0)
        except (TypeError, ValueError):
            return 0.0

    def update_stop_loss(self, symbol: str, sl_price: float) -> bool:
        """
        Move the stop-loss on an open Bybit position (trading stop).
        Uses Bybit's /v5/position/trading-stop endpoint via CCXT private call.
        """
        raw_symbol = symbol.replace("/", "").replace(":USDT", "")
        try:
            self.ex.private_post_v5_position_trading_stop(
                {
                    "category": "linear",
                    "symbol": raw_symbol,
                    "stopLoss": str(round(sl_price, 4)),
                }
            )
            log.debug(f"SL updated {symbol} → {sl_price:.4f}")
            return True
        except Exception as e:
            log.warning(f"update_stop_loss {symbol}: {e}")
            return False

    def fetch_ohlcv(self, symbol: str, timeframe: str, limit: int = 300) -> list:
        """Fetch recent OHLCV candles from the exchange.

        Args:
            symbol: Trading symbol, e.g. ``"BTC/USDT:USDT"``.
            timeframe: ccxt timeframe string, e.g. ``"1h"``.
            limit: Maximum number of most-recent candles to return.

        Returns:
            A list of ``[timestamp_ms, open, high, low, close, volume]`` rows.

        Retries a transient transport error a few times (this is the signal feed
        for the whole tick — a momentary blip should not abort it). A persistent
        failure re-raises so the caller's tick loop can skip the bar rather than
        trade off stale data.
        """
        return self._retry_read(
            lambda: self.ex.fetch_ohlcv(symbol, timeframe, limit=limit),
            label="fetch_ohlcv",
        )

    def server_time_ms(self) -> int | None:
        """Exchange server time in epoch milliseconds, or ``None`` on failure.

        Used by the health checker to detect local clock drift (Bybit rejects
        requests whose timestamp drifts past its recv_window). Best-effort: any
        exchange/transport error returns ``None`` so the caller treats it as an
        unavailable signal rather than a crash."""
        try:
            ms = self._retry_read(self.ex.fetch_time, label="server_time_ms")
            return int(ms) if ms is not None else None
        except Exception as e:
            log.warning(f"server_time_ms failed: {e}")
            return None


class PostOnlyExecutor:
    """Stateful 'post-only first, fall back to market' entry executor.

    Wraps any broker exposing ``place_order``, ``order_filled`` and
    ``cancel_order`` (the live :class:`Broker` or a test mock). For each symbol it
    keeps trying a passive maker (PostOnly) limit order; if the order is still
    unfilled after ``fallback_bars`` attempts (one per bar/tick) it crosses the
    spread with a market order so the position doesn't drift indefinitely from
    target.

    Call :meth:`execute` once per bar/tick per symbol while the entry is still
    wanted. It returns the *filled* order (maker fill or the market fallback), or
    ``None`` when the order is resting passively and has not yet filled. The
    caller registers the position only on a non-``None`` return.

    Rationale: market entries pay the taker fee + cross the spread every time;
    posting passively captures the maker fee/rebate and avoids the spread on the
    fills that rest, while the bounded fallback caps the adverse-selection cost of
    the fills that don't (a limit that never fills while price runs away). The
    backtest study (analysis/execution_study) quantifies the expected saving.
    """

    def __init__(self, broker, fallback_bars: int = 2):
        self.broker = broker
        self.fallback_bars = max(int(fallback_bars), 0)
        # symbol -> {"order": dict|None, "attempts": int}
        self._pending: dict = {}

    def pending_attempts(self, symbol: str) -> int:
        """How many passive attempts have been made for *symbol* so far."""
        st = self._pending.get(symbol)
        return st["attempts"] if st else 0

    def execute(
        self,
        symbol: str,
        side: str,
        size: float,
        sl_price: float,
        tp_price: float,
        limit_price: float,
    ) -> dict | None:
        """Advance the post-only state machine for *symbol* by one bar.

        Returns the filled order (maker or market fallback) or None if the
        passive order is still resting unfilled.
        """
        state = self._pending.get(symbol)

        # 1. A passive order from a previous bar may have filled meanwhile.
        if state is not None and state.get("order") is not None:
            resting = state["order"]
            if self.broker.order_filled(symbol, resting):
                self._pending.pop(symbol, None)
                log.info(f"[green]{symbol}: post-only order filled as maker[/green]")
                return resting
            # Still unfilled — cancel the stale resting order before re-deciding.
            self.broker.cancel_order(symbol, resting["id"])

        attempts = state["attempts"] if state else 0

        # 2. Decide this bar: another passive attempt, or the market fallback.
        if attempts < self.fallback_bars:
            order = self.broker.place_order(
                symbol,
                side,
                size,
                sl_price,
                tp_price,
                order_type="limit",
                limit_price=limit_price,
                post_only=True,
            )
            attempts += 1
            if order is None:
                # Exchange rejected the post-only order (it would have crossed).
                # Count it as a miss and retry / fall back on the next bar.
                self._pending[symbol] = {"order": None, "attempts": attempts}
                return None
            if self.broker.order_filled(symbol, order):
                self._pending.pop(symbol, None)
                return order
            # Resting passively; remember it and wait for the next bar.
            self._pending[symbol] = {"order": order, "attempts": attempts}
            log.info(
                f"[yellow]{symbol}: post-only resting "
                f"(attempt {attempts}/{self.fallback_bars})[/yellow]"
            )
            return None

        # 3. Fallback: cross the spread as a taker to guarantee the fill.
        log.info(
            f"[cyan]{symbol}: post-only exhausted after {attempts} bars "
            f"— market fallback[/cyan]"
        )
        order = self.broker.place_order(
            symbol,
            side,
            size,
            sl_price,
            tp_price,
            order_type="market",
        )
        self._pending.pop(symbol, None)
        return order

    def reset(self, symbol: str | None = None) -> None:
        """Forget pending state (call when an entry is no longer wanted)."""
        if symbol is None:
            self._pending.clear()
        else:
            self._pending.pop(symbol, None)
