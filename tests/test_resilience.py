"""Chaos tests for live/resilience.py — retry, circuit breaker, validators.

The theme throughout: inject failures (functions/brokers that raise, return
garbage, or stay down) and assert the primitives degrade loudly and predictably
— never hang, never swallow the real error, never act on bad data.
"""

import time

import pandas as pd
import pytest

from live.resilience import (
    CircuitBreaker,
    CircuitOpenError,
    InvalidResponseError,
    retry_call,
    validate_equity,
    validate_ohlcv,
    validate_order,
    validate_position,
)

# ── retry_call ────────────────────────────────────────────────────────────────


def test_retry_returns_on_first_success():
    calls = []
    out = retry_call(lambda: calls.append(1) or "ok", sleep_fn=lambda _: None)
    assert out == "ok"
    assert len(calls) == 1


def test_retry_succeeds_after_transient_failures():
    attempts = {"n": 0}

    def flaky():
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise ConnectionError("timeout")
        return "recovered"

    out = retry_call(flaky, attempts=5, sleep_fn=lambda _: None)
    assert out == "recovered"
    assert attempts["n"] == 3


def test_retry_reraises_last_exception_after_exhaustion():
    def always_fails():
        raise TimeoutError("exchange 500")

    with pytest.raises(TimeoutError, match="exchange 500"):
        retry_call(always_fails, attempts=3, sleep_fn=lambda _: None)


def test_retry_exponential_backoff_delays():
    delays = []

    def always_fails():
        raise ConnectionError("down")

    with pytest.raises(ConnectionError):
        retry_call(
            always_fails,
            attempts=4,
            base_delay=1.0,
            backoff=2.0,
            max_delay=100.0,
            sleep_fn=delays.append,
        )
    # delays before attempts 2,3,4 → 1, 2, 4 (last attempt has no sleep after)
    assert delays == [1.0, 2.0, 4.0]


def test_retry_respects_max_delay_cap():
    delays = []
    with pytest.raises(ConnectionError):
        retry_call(
            lambda: (_ for _ in ()).throw(ConnectionError()),
            attempts=5,
            base_delay=10.0,
            backoff=10.0,
            max_delay=15.0,
            sleep_fn=delays.append,
        )
    assert all(d <= 15.0 for d in delays)


def test_retry_does_not_retry_unmatched_exception():
    calls = []

    def raises_value():
        calls.append(1)
        raise ValueError("auth invalid")

    with pytest.raises(ValueError):
        retry_call(raises_value, attempts=3, exceptions=(ConnectionError,), sleep_fn=lambda _: None)
    assert len(calls) == 1  # not retried


def test_retry_on_predicate_can_stop_early():
    calls = []

    def raises():
        calls.append(1)
        raise RuntimeError("insufficient balance")

    # retry_on returns False for "insufficient" → do not retry
    with pytest.raises(RuntimeError):
        retry_call(
            raises,
            attempts=5,
            retry_on=lambda e: "insufficient" not in str(e),
            sleep_fn=lambda _: None,
        )
    assert len(calls) == 1


def test_retry_attempts_one_disables_retry():
    calls = []
    with pytest.raises(ConnectionError):
        retry_call(
            lambda: calls.append(1) or (_ for _ in ()).throw(ConnectionError()),
            attempts=1,
            sleep_fn=lambda _: None,
        )
    assert len(calls) == 1


def test_retry_on_retry_hook_fires():
    seen = []

    def flaky():
        raise ConnectionError("x")

    with pytest.raises(ConnectionError):
        retry_call(
            flaky,
            attempts=3,
            on_retry=lambda n, e, d: seen.append((n, d)),
            sleep_fn=lambda _: None,
        )
    assert [n for n, _ in seen] == [1, 2]


# ── CircuitBreaker ────────────────────────────────────────────────────────────


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def advance(self, dt):
        self.t += dt


def test_breaker_opens_after_threshold_consecutive_failures():
    cb = CircuitBreaker(threshold=3, cooldown=60, clock=FakeClock())
    for _ in range(2):
        cb.record_failure()
    assert not cb.is_open  # 2 < 3
    cb.record_failure()
    assert cb.is_open
    assert cb.failures == 3


def test_breaker_success_resets_failure_count():
    cb = CircuitBreaker(threshold=3, clock=FakeClock())
    cb.record_failure()
    cb.record_failure()
    cb.record_success()
    cb.record_failure()
    assert not cb.is_open  # streak was reset, only 1 failure since
    assert cb.failures == 1


def test_breaker_call_rejects_while_open():
    cb = CircuitBreaker(threshold=1, cooldown=60, clock=FakeClock())
    cb.record_failure()  # opens immediately
    with pytest.raises(CircuitOpenError):
        cb.call(lambda: "should not run")


def test_breaker_half_open_probe_after_cooldown_then_close():
    clock = FakeClock()
    cb = CircuitBreaker(threshold=1, cooldown=30, clock=clock)
    cb.record_failure()
    assert cb.is_open
    clock.advance(31)
    assert cb.state == "half_open"
    # a successful probe closes it
    out = cb.call(lambda: "ok")
    assert out == "ok"
    assert cb.state == "closed"
    assert cb.failures == 0


def test_breaker_half_open_probe_failure_reopens():
    clock = FakeClock()
    cb = CircuitBreaker(threshold=1, cooldown=30, clock=clock)
    cb.record_failure()
    clock.advance(31)
    assert cb.state == "half_open"
    with pytest.raises(RuntimeError):
        cb.call(lambda: (_ for _ in ()).throw(RuntimeError("still down")))
    # re-opened, and the cooldown clock restarted
    assert cb.is_open
    clock.advance(1)
    assert cb.is_open


def test_breaker_call_counts_failure_and_reraises():
    cb = CircuitBreaker(threshold=2, clock=FakeClock())
    with pytest.raises(ValueError):
        cb.call(lambda: (_ for _ in ()).throw(ValueError("boom")))
    assert cb.failures == 1
    assert not cb.is_open


def test_breaker_on_open_hook_fires_once():
    opened = []
    cb = CircuitBreaker(threshold=2, clock=FakeClock(), on_open=lambda b, e: opened.append(e))
    cb.record_failure()
    cb.record_failure()  # opens
    cb.record_failure()  # already open — no second fire
    assert len(opened) == 1


def test_breaker_on_close_hook_fires_on_recovery():
    closed = []
    clock = FakeClock()
    cb = CircuitBreaker(threshold=1, cooldown=10, clock=clock, on_close=lambda b: closed.append(1))
    cb.record_failure()
    clock.advance(11)
    cb.record_success()
    assert len(closed) == 1


def test_breaker_reset_forces_closed():
    cb = CircuitBreaker(threshold=1, clock=FakeClock())
    cb.record_failure()
    assert cb.is_open
    cb.reset()
    assert cb.state == "closed"
    assert cb.failures == 0


def test_retry_and_breaker_compose():
    """retry rides a blip; once the breaker is open it short-circuits fast."""
    clock = FakeClock()
    cb = CircuitBreaker(threshold=2, cooldown=60, clock=clock)

    def down():
        raise ConnectionError("down")

    # Two failed guarded calls (each retried internally then surfaced) open it.
    for _ in range(2):
        with pytest.raises(ConnectionError):
            cb.call(lambda: retry_call(down, attempts=2, sleep_fn=lambda _: None))
    assert cb.is_open
    # Now the breaker refuses without even invoking the function.
    with pytest.raises(CircuitOpenError):
        cb.call(lambda: retry_call(down, attempts=2, sleep_fn=lambda _: None))


# ── validators ────────────────────────────────────────────────────────────────


def test_validate_equity_accepts_good_values():
    assert validate_equity(10_000.0) == 10_000.0
    assert validate_equity("250.5") == 250.5
    assert validate_equity(0) == 0.0  # empty account is a real state


@pytest.mark.parametrize("bad", [None, "abc", float("nan"), -1.0, object()])
def test_validate_equity_rejects_bad_values(bad):
    with pytest.raises(InvalidResponseError):
        validate_equity(bad)


def test_validate_position_accepts_flat_and_open():
    assert validate_position({"contracts": 0, "side": ""}) == {"contracts": 0, "side": ""}
    ok = {"contracts": 1.5, "side": "long", "entryPrice": 100}
    assert validate_position(ok) is ok


@pytest.mark.parametrize(
    "bad",
    [
        "not a dict",
        {"contracts": "xx"},
        {"contracts": float("nan")},
        {"contracts": -2, "side": "long"},
        {"contracts": 1, "side": "sideways"},
        {"contracts": 1, "side": ""},  # open but no side
    ],
)
def test_validate_position_rejects_bad_shapes(bad):
    with pytest.raises(InvalidResponseError):
        validate_position(bad)


def test_validate_order_requires_id():
    assert validate_order({"id": "abc123"})["id"] == "abc123"
    with pytest.raises(InvalidResponseError):
        validate_order({"status": "open"})
    with pytest.raises(InvalidResponseError):
        validate_order({"id": ""})
    with pytest.raises(InvalidResponseError):
        validate_order(None)


def _ohlcv(n=5, close=100.0):
    return pd.DataFrame(
        {
            "open": [close] * n,
            "high": [close] * n,
            "low": [close] * n,
            "close": [close] * n,
            "volume": [1.0] * n,
        }
    )


def test_validate_ohlcv_accepts_good_frame():
    df = _ohlcv()
    assert validate_ohlcv(df) is df


def test_validate_ohlcv_rejects_empty():
    with pytest.raises(InvalidResponseError):
        validate_ohlcv(_ohlcv(0))


def test_validate_ohlcv_rejects_missing_columns():
    df = _ohlcv().drop(columns=["volume"])
    with pytest.raises(InvalidResponseError):
        validate_ohlcv(df)


def test_validate_ohlcv_rejects_too_few_rows():
    with pytest.raises(InvalidResponseError):
        validate_ohlcv(_ohlcv(1), min_rows=2)


def test_validate_ohlcv_rejects_nonpositive_close():
    df = _ohlcv()
    df.loc[df.index[-1], "close"] = 0.0
    with pytest.raises(InvalidResponseError):
        validate_ohlcv(df)


def test_validate_ohlcv_rejects_non_dataframe():
    with pytest.raises(InvalidResponseError):
        validate_ohlcv([[1, 2, 3]])


def test_retry_real_sleep_is_bounded():
    """Smoke: with a tiny real sleep the call still completes quickly."""
    start = time.monotonic()
    with pytest.raises(ConnectionError):
        retry_call(
            lambda: (_ for _ in ()).throw(ConnectionError()),
            attempts=2,
            base_delay=0.01,
        )
    assert time.monotonic() - start < 1.0
