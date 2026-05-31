"""Chaos tests for execution/broker.py's retry-on-transient read path.

The Broker wraps every exchange call in a try/except that degrades to a safe
default. PR-this-round layers bounded retry *underneath* that for idempotent
reads, so a momentary network blip is ridden out before the safe default kicks
in — while a deterministic error (auth, bad request) still fails fast and order
*writes* are never auto-retried (they are not idempotent → double-fill risk).

These tests inject a FlakyExchange that fails the first N calls with a chosen
exception class, plus a recording no-op sleep, and assert:
  * transient errors are retried and eventually succeed;
  * non-transient errors propagate on the first failure (no wasted attempts);
  * a persistent transient failure still degrades to the method's safe default;
  * fetch_ohlcv (no try/except) re-raises only after exhausting attempts;
  * order placement is NOT routed through retry.
"""

from __future__ import annotations

import pytest

from execution.broker import Broker, _is_transient_error


# ── transient classification ─────────────────────────────────────────────────


class NetworkError(Exception):
    """Stand-in for ccxt.NetworkError (matched by class name)."""


class RequestTimeout(NetworkError):
    pass


class RateLimitExceeded(NetworkError):
    pass


class AuthenticationError(Exception):
    """Stand-in for ccxt.AuthenticationError — deterministic, never retried."""


class InsufficientFunds(Exception):
    pass


@pytest.mark.parametrize(
    "exc",
    [
        NetworkError("blip"),
        RequestTimeout("slow"),
        RateLimitExceeded("429"),
        ConnectionResetError("reset"),
        TimeoutError("timed out"),
        OSError("socket"),
    ],
)
def test_transient_errors_are_classified_transient(exc):
    assert _is_transient_error(exc) is True


@pytest.mark.parametrize(
    "exc",
    [
        AuthenticationError("bad key"),
        InsufficientFunds("no margin"),
        ValueError("garbage"),
        RuntimeError("generic ExchangeError"),
    ],
)
def test_deterministic_errors_are_not_transient(exc):
    assert _is_transient_error(exc) is False


# ── flaky exchange double ─────────────────────────────────────────────────────


class FlakyExchange:
    """Fails the first ``fail_times`` calls to each named method with ``exc_cls``.

    Records every call so a test can assert how many attempts actually happened.
    """

    def __init__(self, fail_times: int = 0, exc_cls: type[BaseException] = NetworkError):
        self.fail_times = fail_times
        self.exc_cls = exc_cls
        self.calls: dict[str, int] = {}
        self.balance = {"USDT": {"total": 4242.0}}
        self.positions = [{"contracts": 2.0, "side": "long"}]
        self.order = {"id": "O1", "status": "closed", "filled": 1.0, "amount": 1.0}
        self.ohlcv = [[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12]]
        self.ticker = {"bid": 100.0, "ask": 100.5}

    def _gate(self, name: str):
        self.calls[name] = self.calls.get(name, 0) + 1
        if self.calls[name] <= self.fail_times:
            raise self.exc_cls(f"{name} transient failure #{self.calls[name]}")

    def fetch_balance(self, params=None):
        self._gate("fetch_balance")
        return self.balance

    def fetch_positions(self, symbols):
        self._gate("fetch_positions")
        return self.positions

    def fetch_order(self, order_id, symbol):
        self._gate("fetch_order")
        return self.order

    def fetch_ticker(self, symbol):
        self._gate("fetch_ticker")
        return self.ticker

    def fetch_ohlcv(self, symbol, timeframe, limit=300):
        self._gate("fetch_ohlcv")
        return self.ohlcv

    def fetch_time(self):
        self._gate("fetch_time")
        return 1_700_000_000_000

    def create_order(self, **kw):
        self._gate("create_order")
        return {"id": "NEW", **kw}


def _broker(ex, *, attempts=3):
    """Build a Broker bypassing __init__ but with retry config wired up."""
    b = Broker.__new__(Broker)
    b.ex = ex
    b._retry_attempts = attempts
    b._retry_base_delay = 0.0  # no real waiting in tests
    b._retry_max_delay = 0.0
    b._sleep_calls: list[float] = []
    b._sleep_fn = b._sleep_calls.append
    return b


# ── retry rides out a transient blip ──────────────────────────────────────────


def test_get_equity_retries_transient_then_succeeds():
    ex = FlakyExchange(fail_times=2, exc_cls=RequestTimeout)
    b = _broker(ex, attempts=3)
    assert b.get_equity() == 4242.0
    assert ex.calls["fetch_balance"] == 3  # 2 failures + 1 success
    assert len(b._sleep_calls) == 2  # slept before each retry


def test_get_position_state_retries_then_open():
    ex = FlakyExchange(fail_times=1, exc_cls=NetworkError)
    b = _broker(ex)
    q = b.get_position_state("BTC/USDT:USDT")
    assert q.status.value == "open"
    assert ex.calls["fetch_positions"] == 2


def test_fetch_ohlcv_retries_then_returns_rows():
    ex = FlakyExchange(fail_times=2, exc_cls=ConnectionResetError)
    b = _broker(ex, attempts=3)
    rows = b.fetch_ohlcv("BTC/USDT:USDT", "1h", limit=2)
    assert rows == ex.ohlcv
    assert ex.calls["fetch_ohlcv"] == 3


def test_server_time_retries_then_succeeds():
    ex = FlakyExchange(fail_times=1, exc_cls=TimeoutError)
    b = _broker(ex)
    assert b.server_time_ms() == 1_700_000_000_000
    assert ex.calls["fetch_time"] == 2


def test_best_quote_retries_then_succeeds():
    ex = FlakyExchange(fail_times=1, exc_cls=RateLimitExceeded)
    b = _broker(ex)
    assert b.best_quote("BTC/USDT:USDT") == (100.0, 100.5)
    assert ex.calls["fetch_ticker"] == 2


# ── deterministic error fails fast ────────────────────────────────────────────


def test_auth_error_is_not_retried_in_equity():
    ex = FlakyExchange(fail_times=99, exc_cls=AuthenticationError)
    b = _broker(ex, attempts=5)
    # degrades to safe default, but only ONE call (no retry burned on auth)
    assert b.get_equity() == 0.0
    assert ex.calls["fetch_balance"] == 1
    assert b._sleep_calls == []


def test_auth_error_propagates_immediately_in_fetch_ohlcv():
    ex = FlakyExchange(fail_times=99, exc_cls=AuthenticationError)
    b = _broker(ex, attempts=5)
    with pytest.raises(AuthenticationError):
        b.fetch_ohlcv("BTC/USDT:USDT", "1h")
    assert ex.calls["fetch_ohlcv"] == 1


# ── persistent transient failure still degrades safely ────────────────────────


def test_persistent_transient_degrades_to_safe_default():
    ex = FlakyExchange(fail_times=99, exc_cls=NetworkError)
    b = _broker(ex, attempts=3)
    # all 3 attempts fail → caller try/except returns the safe default
    assert b.get_equity() == 0.0
    assert ex.calls["fetch_balance"] == 3
    assert len(b._sleep_calls) == 2


def test_persistent_transient_position_returns_unknown():
    ex = FlakyExchange(fail_times=99, exc_cls=RequestTimeout)
    b = _broker(ex, attempts=2)
    q = b.get_position_state("BTC/USDT:USDT")
    assert q.status.value == "unknown"
    assert ex.calls["fetch_positions"] == 2


def test_persistent_transient_fetch_ohlcv_reraises():
    ex = FlakyExchange(fail_times=99, exc_cls=RequestTimeout)
    b = _broker(ex, attempts=3)
    with pytest.raises(RequestTimeout):
        b.fetch_ohlcv("BTC/USDT:USDT", "1h")
    assert ex.calls["fetch_ohlcv"] == 3


# ── writes are never auto-retried ─────────────────────────────────────────────


def test_place_order_is_not_routed_through_retry():
    # A transient failure on create_order must NOT be retried (double-fill risk):
    # one attempt, then the method's own try/except returns None.
    ex = FlakyExchange(fail_times=99, exc_cls=NetworkError)
    b = _broker(ex, attempts=5)
    result = b.place_order("BTC/USDT:USDT", "buy", 1.0, 90.0, 110.0)
    assert result is None
    assert ex.calls["create_order"] == 1  # exactly once — no retry on a write


def test_successful_write_calls_create_order_once():
    ex = FlakyExchange(fail_times=0)
    b = _broker(ex, attempts=5)
    out = b.place_market_order("BTC/USDT:USDT", "buy", 1.0)
    assert out["id"] == "NEW"
    assert ex.calls["create_order"] == 1


# ── bypass-constructed broker (no retry attrs) behaves as pre-retry ───────────


def test_broker_without_retry_attrs_does_single_attempt():
    ex = FlakyExchange(fail_times=1, exc_cls=NetworkError)
    b = Broker.__new__(Broker)
    b.ex = ex  # no _retry_* attrs set at all
    # getattr defaults → attempts=1 → no retry → safe default after one failure
    assert b.get_equity() == 0.0
    assert ex.calls["fetch_balance"] == 1
