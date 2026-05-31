"""
Fault-tolerance primitives for the live trading path.

Three building blocks, all dependency-free and fully injectable (clock + sleep)
so they unit-test deterministically:

  * :func:`retry_call` — call a flaky function with bounded exponential backoff,
    re-raising the last error if every attempt fails. Wrap *transient* external
    calls (a Bybit timeout, a 5xx, a dropped connection) so a single network
    blip doesn't abort a tick.

  * :class:`CircuitBreaker` — latch after ``threshold`` *consecutive* failures and
    refuse further calls for a ``cooldown`` window, then allow a single half-open
    probe. Pairs with :func:`retry_call`: retry rides out a blip, the breaker
    stops us from hammering (and mis-trading against) an exchange that is hard
    down. This is the API-call analogue of the equity circuit breakers already in
    ``risk.manager`` — those guard the *book*, this guards the *connection*.

  * Response validators (:func:`validate_equity`, :func:`validate_position`,
    :func:`validate_order`, :func:`validate_ohlcv`) — assert an exchange payload
    has the shape and sanity the trader assumes *before* it acts on it, so a
    malformed/empty/NaN response fails loud (``InvalidResponseError``) instead of
    silently sizing a trade off garbage.

Design rule for the whole live path: every external call has a failure path and
no failure is silent. These primitives are the shared vocabulary for that rule.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Sequence, TypeVar

from utils.logger import get_logger

log = get_logger("resilience")

T = TypeVar("T")


class CircuitOpenError(RuntimeError):
    """Raised when a call is attempted while a :class:`CircuitBreaker` is open."""


class InvalidResponseError(ValueError):
    """Raised when an exchange response fails shape / sanity validation."""


# ── Retry with exponential backoff ────────────────────────────────────────────


def retry_call(
    fn: Callable[[], T],
    *,
    attempts: int = 3,
    base_delay: float = 0.5,
    max_delay: float = 8.0,
    backoff: float = 2.0,
    exceptions: tuple[type[BaseException], ...] = (Exception,),
    retry_on: Callable[[BaseException], bool] | None = None,
    on_retry: Callable[[int, BaseException, float], None] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    label: str = "call",
) -> T:
    """Call ``fn()`` up to ``attempts`` times with exponential backoff.

    Returns ``fn``'s result on the first success. If every attempt raises one of
    ``exceptions`` the *last* exception is re-raised (never swallowed). An
    exception not in ``exceptions`` — or one ``retry_on`` rejects — propagates
    immediately without consuming the remaining attempts (e.g. an auth error is
    not worth retrying).

    Args:
        attempts: total tries (``>=1``). ``1`` disables retrying.
        base_delay / backoff / max_delay: delay before retry *n* (1-indexed) is
            ``min(max_delay, base_delay * backoff ** (n-1))``.
        exceptions: exception types that count as transient/retryable.
        retry_on: optional extra predicate; return ``False`` to stop retrying a
            matched exception (e.g. inspect the message for "auth"/"insufficient").
        on_retry: optional ``(attempt, exc, delay)`` hook fired before each sleep.
        sleep_fn: injectable sleep (tests pass a no-op / recorder).
    """
    n = max(1, int(attempts))
    last: BaseException | None = None
    for i in range(n):
        try:
            return fn()
        except exceptions as e:  # type: ignore[misc]
            last = e
            if retry_on is not None and not retry_on(e):
                raise
            if i == n - 1:
                break
            delay = min(max_delay, base_delay * (backoff**i))
            if on_retry is not None:
                on_retry(i + 1, e, delay)
            log.warning(
                f"{label}: attempt {i + 1}/{n} failed ({type(e).__name__}: {e}) — "
                f"retrying in {delay:.2f}s"
            )
            sleep_fn(delay)
    # Exhausted every attempt — surface the real cause.
    assert last is not None  # for type-checkers; the loop ran at least once
    raise last


# ── Circuit breaker ───────────────────────────────────────────────────────────


@dataclass
class CircuitBreaker:
    """Trip open after ``threshold`` consecutive failures; cool down, then probe.

    States:
        * ``closed``    — calls flow; failures are counted.
        * ``open``      — calls are rejected with :class:`CircuitOpenError` until
                          ``cooldown`` seconds have elapsed since it tripped.
        * ``half_open`` — the cooldown passed; the *next* call is allowed through
                          as a single probe. Its success closes the breaker; its
                          failure re-opens it for another cooldown.

    The clock is injectable (``clock`` defaults to ``time.monotonic`` so it is
    immune to wall-clock/NTP jumps). ``on_open`` / ``on_close`` hooks let callers
    raise an alert exactly once per state transition (e.g. pause trading + notify
    on open).
    """

    threshold: int = 3
    cooldown: float = 60.0
    name: str = "breaker"
    on_open: Callable[["CircuitBreaker", BaseException | None], None] | None = None
    on_close: Callable[["CircuitBreaker"], None] | None = None
    clock: Callable[[], float] = time.monotonic
    _failures: int = field(default=0, init=False)
    _opened_at: float | None = field(default=None, init=False)
    _state: str = field(default="closed", init=False)

    @property
    def state(self) -> str:
        """Current state, lazily transitioning ``open`` → ``half_open`` on cooldown."""
        if self._state == "open" and self._opened_at is not None:
            if self.clock() - self._opened_at >= self.cooldown:
                self._state = "half_open"
        return self._state

    @property
    def is_open(self) -> bool:
        return self.state == "open"

    @property
    def failures(self) -> int:
        return self._failures

    def allow(self) -> bool:
        """True if a call may proceed (closed or half-open probe)."""
        return self.state != "open"

    def record_success(self) -> None:
        was = self._state
        self._failures = 0
        self._opened_at = None
        self._state = "closed"
        if was != "closed" and self.on_close is not None:
            self.on_close(self)

    def record_failure(self, exc: BaseException | None = None) -> None:
        self._failures += 1
        # half-open probe failing, or crossing the threshold while closed → open.
        if self._failures >= self.threshold and self._state != "open":
            self._state = "open"
            self._opened_at = self.clock()
            log.error(
                f"[red]circuit '{self.name}' OPEN after {self._failures} "
                f"consecutive failures — pausing for {self.cooldown:.0f}s[/red]"
            )
            if self.on_open is not None:
                self.on_open(self, exc)

    def call(self, fn: Callable[[], T]) -> T:
        """Run ``fn`` through the breaker.

        Raises :class:`CircuitOpenError` immediately if the breaker is open;
        otherwise runs ``fn``, recording the outcome and re-raising any error.
        """
        if not self.allow():
            raise CircuitOpenError(
                f"{self.name}: circuit open after {self._failures} consecutive "
                f"failures — refusing call during cooldown"
            )
        try:
            result = fn()
        except Exception as e:
            self.record_failure(e)
            raise
        self.record_success()
        return result

    def reset(self) -> None:
        """Force the breaker fully closed (operator resume / tests)."""
        self._failures = 0
        self._opened_at = None
        self._state = "closed"


# ── Response validators ───────────────────────────────────────────────────────
#
# Validate an exchange payload *before* the trader acts on it. Each raises
# InvalidResponseError on a malformed/insane value so the caller can treat it the
# same as any other transient failure (retry / breaker / skip-the-tick) rather
# than sizing a trade off NaN, a negative balance, or a missing order id.


def validate_equity(value: object) -> float:
    """Validate an account-equity reading; return it coerced to ``float``.

    Rejects non-numeric, ``NaN`` and negative values. Zero is allowed through
    (an empty account is a real, if untradeable, state — the balance *floor* is a
    preflight/health concern, not a shape error)."""
    try:
        eq = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as e:
        raise InvalidResponseError(f"equity not numeric: {value!r}") from e
    if eq != eq:  # NaN
        raise InvalidResponseError("equity is NaN")
    if eq < 0:
        raise InvalidResponseError(f"equity is negative: {eq}")
    return eq


def validate_position(pos: object) -> dict:
    """Validate a ccxt position dict the trader will read size/side from.

    Ensures it is a dict whose ``contracts`` coerces to a finite, non-negative
    number and whose ``side`` (when present) is a recognised value. Returns the
    dict unchanged on success."""
    if not isinstance(pos, dict):
        raise InvalidResponseError(f"position is not a dict: {type(pos).__name__}")
    raw = pos.get("contracts", 0)
    try:
        contracts = float(raw or 0)
    except (TypeError, ValueError) as e:
        raise InvalidResponseError(f"position 'contracts' not numeric: {raw!r}") from e
    if contracts != contracts:
        raise InvalidResponseError("position 'contracts' is NaN")
    if contracts < 0:
        raise InvalidResponseError(f"position 'contracts' is negative: {contracts}")
    side = str(pos.get("side", "") or "").lower()
    if side not in {"", "long", "short", "buy", "sell"}:
        raise InvalidResponseError(f"position 'side' unrecognised: {side!r}")
    if contracts > 0 and side == "":
        raise InvalidResponseError("open position (contracts > 0) has no side")
    return pos


def validate_order(order: object) -> dict:
    """Validate an order-placement response carries a usable id.

    The live trader tracks pending entries by ``order['id']``; an order dict
    without one is unusable (we could never confirm or cancel it)."""
    if not isinstance(order, dict):
        raise InvalidResponseError(f"order is not a dict: {type(order).__name__}")
    oid = order.get("id")
    if oid is None or str(oid) == "":
        raise InvalidResponseError(f"order has no id: {order!r}")
    return order


_OHLCV_COLS: Sequence[str] = ("open", "high", "low", "close", "volume")


def validate_ohlcv(df: object, *, min_rows: int = 2) -> object:
    """Validate a freshly fetched OHLCV DataFrame before indicators run.

    Checks it is a non-empty pandas frame with the OHLCV columns and at least
    ``min_rows`` rows (the trader reads ``iloc[-2]`` / ``iloc[-1]``), and that the
    most recent close is a finite positive price. Returns the frame unchanged."""
    # Imported lazily so this module stays importable without pandas.
    try:
        import pandas as pd
    except Exception:  # pragma: no cover - pandas is a hard dep in practice
        return df
    if not isinstance(df, pd.DataFrame):
        raise InvalidResponseError(f"OHLCV is not a DataFrame: {type(df).__name__}")
    if df.empty:
        raise InvalidResponseError("OHLCV frame is empty")
    missing = [c for c in _OHLCV_COLS if c not in df.columns]
    if missing:
        raise InvalidResponseError(f"OHLCV missing columns: {missing}")
    if len(df) < min_rows:
        raise InvalidResponseError(f"OHLCV has {len(df)} rows, need >= {min_rows}")
    close = df["close"].iloc[-1]
    try:
        c = float(close)
    except (TypeError, ValueError) as e:
        raise InvalidResponseError(f"latest close not numeric: {close!r}") from e
    if c != c or c <= 0:
        raise InvalidResponseError(f"latest close is non-positive / NaN: {c}")
    return df
