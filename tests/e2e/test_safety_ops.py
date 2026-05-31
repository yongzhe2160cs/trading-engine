"""
E2E #13 — Live-money safety operations: emergency close & pre-flight.

Two operator-facing safety paths, exercised against in-memory brokers (no keys):

  * ``emergency_close_all`` — market-closes every open position, cancels resting
    orders first, tolerates per-symbol failures, and fires a critical alert.
  * ``run_preflight`` / ``assert_preflight`` — the startup go/no-go: connectivity,
    minimum balance, and no unmanaged positions. A healthy account clears; a
    thin or unreachable one is refused with a ``PreflightError``.
"""

from __future__ import annotations

import pytest

from live.emergency_close import emergency_close_all
from live.preflight import PreflightError, assert_preflight, run_preflight
from tests.e2e.synth import FakeBroker

S1 = "BTC/USDT:USDT"
S2 = "ETH/USDT:USDT"


@pytest.fixture(autouse=True)
def _isolate_local_state(monkeypatch):
    """Keep emergency-close's universe deterministic: no on-disk local state."""
    monkeypatch.setattr("live.emergency_close.load_state", lambda *a, **k: {})


# ── emergency close ─────────────────────────────────────────────────────────


def test_emergency_close_flattens_open_positions():
    broker = FakeBroker(10_000.0, positions={
        S1: {"contracts": 2.0, "side": "long"},
        S2: {"contracts": 1.5, "side": "short"},
    })
    notes: list = []
    results = emergency_close_all(broker, symbols=[S1, S2],
                                  notify=lambda m, level="info", **k: notes.append((level, m)))

    assert {r.symbol for r in results} == {S1, S2}
    assert all(r.closed for r in results)
    assert {c[0] for c in broker.closes} == {S1, S2}
    assert set(broker.cancels) == {S1, S2}  # resting orders cancelled first
    assert any(level == "critical" for level, _ in notes)


def test_emergency_close_skips_flat_symbols():
    broker = FakeBroker(10_000.0, positions={S1: {"contracts": 2.0, "side": "long"}})
    results = emergency_close_all(broker, symbols=[S1, S2], notify=lambda *a, **k: None)
    # Only the symbol that actually had a position is acted on.
    assert {r.symbol for r in results} == {S1}
    assert broker.closes == [(S1, "long", 2.0)]


def test_emergency_close_records_failed_close():
    """A close that the exchange rejects (returns None) is recorded as a failure,
    not silently dropped — and doesn't block the other symbols."""
    class HalfFailBroker(FakeBroker):
        def close_position(self, symbol, side, size):
            self.closes.append((symbol, side, size))
            if symbol == S1:
                return None  # exchange rejected
            self._positions.pop(symbol, None)
            return {"id": "ok"}

    broker = HalfFailBroker(10_000.0, positions={
        S1: {"contracts": 2.0, "side": "long"},
        S2: {"contracts": 1.0, "side": "long"},
    })
    results = {r.symbol: r for r in emergency_close_all(broker, symbols=[S1, S2],
                                                        notify=lambda *a, **k: None)}
    assert results[S1].closed is False
    assert results[S2].closed is True


# ── preflight ───────────────────────────────────────────────────────────────


def test_preflight_passes_for_healthy_account():
    broker = FakeBroker(10_000.0)  # flat, funded
    results = run_preflight(broker, symbols=[S1, S2], min_balance=100.0,
                            require_credentials=False)
    assert all(r.passed for r in results), [str(r) for r in results if not r.passed]
    # assert_preflight returns the results (does not raise) for a healthy account.
    assert assert_preflight(broker, symbols=[S1, S2], min_balance=100.0,
                            require_credentials=False)


def test_preflight_refuses_thin_balance():
    broker = FakeBroker(50.0)  # below the minimum
    results = run_preflight(broker, symbols=[S1, S2], min_balance=1_000.0,
                            require_credentials=False)
    bal = next(r for r in results if r.name == "min_balance")
    assert bal.passed is False
    with pytest.raises(PreflightError):
        assert_preflight(broker, symbols=[S1, S2], min_balance=1_000.0,
                         require_credentials=False)


def test_preflight_refuses_unreachable_exchange():
    class DeadBroker(FakeBroker):
        def get_equity(self):
            raise ConnectionError("exchange unreachable")

    broker = DeadBroker(10_000.0)
    results = run_preflight(broker, symbols=[S1, S2], min_balance=100.0,
                            require_credentials=False)
    conn = next(r for r in results if r.name == "api_connectivity")
    assert conn.passed is False
    with pytest.raises(PreflightError):
        assert_preflight(broker, symbols=[S1, S2], min_balance=100.0,
                         require_credentials=False)
