"""Tests for live/preflight.py — startup checklist."""

import pytest

import live.preflight as pf
from live.preflight import run_preflight, assert_preflight, PreflightError


class MockBroker:
    def __init__(self, equity=10_000.0, positions=None, equity_raises=False):
        self._equity = equity
        self.positions = positions or {}
        self.equity_raises = equity_raises

    def get_equity(self):
        if self.equity_raises:
            raise RuntimeError("network down")
        return self._equity

    def get_position(self, sym):
        return self.positions.get(sym)


def _result(results, name):
    return next(r for r in results if r.name == name)


@pytest.fixture(autouse=True)
def _no_local_state(monkeypatch):
    monkeypatch.setattr(pf, "load_state", lambda: {})


def test_all_pass_with_credentials(monkeypatch):
    monkeypatch.setattr(pf, "API_KEY", "k")
    monkeypatch.setattr(pf, "API_SECRET", "s")
    results = run_preflight(MockBroker(equity=5_000.0), symbols=["BTC/USDT:USDT"])
    assert _result(results, "api_credentials").passed
    assert _result(results, "api_connectivity").passed
    assert _result(results, "min_balance").passed
    assert _result(results, "no_stuck_positions").passed
    assert _result(results, "risk_limits").passed
    assert _result(results, "risk_limits_sane").passed


def test_missing_credentials_fails(monkeypatch):
    monkeypatch.setattr(pf, "API_KEY", "")
    monkeypatch.setattr(pf, "API_SECRET", "")
    results = run_preflight(MockBroker(), symbols=["BTC/USDT:USDT"])
    assert not _result(results, "api_credentials").passed


def test_zero_equity_fails_connectivity(monkeypatch):
    monkeypatch.setattr(pf, "API_KEY", "k")
    monkeypatch.setattr(pf, "API_SECRET", "s")
    results = run_preflight(MockBroker(equity=0.0), symbols=["BTC/USDT:USDT"])
    assert not _result(results, "api_connectivity").passed


def test_balance_below_minimum_fails(monkeypatch):
    monkeypatch.setattr(pf, "API_KEY", "k")
    monkeypatch.setattr(pf, "API_SECRET", "s")
    results = run_preflight(MockBroker(equity=50.0), symbols=["BTC/USDT:USDT"], min_balance=100.0)
    assert not _result(results, "min_balance").passed


def test_equity_query_raises_fails_connectivity(monkeypatch):
    monkeypatch.setattr(pf, "API_KEY", "k")
    monkeypatch.setattr(pf, "API_SECRET", "s")
    results = run_preflight(MockBroker(equity_raises=True), symbols=["BTC/USDT:USDT"])
    assert not _result(results, "api_connectivity").passed


def test_orphan_position_fails_stuck_check(monkeypatch):
    monkeypatch.setattr(pf, "API_KEY", "k")
    monkeypatch.setattr(pf, "API_SECRET", "s")
    broker = MockBroker(positions={"BTC/USDT:USDT": {"side": "long", "contracts": 1.0}})
    results = run_preflight(broker, symbols=["BTC/USDT:USDT"])
    assert not _result(results, "no_stuck_positions").passed


def test_tracked_position_passes_stuck_check(monkeypatch):
    from risk.manager import Position

    monkeypatch.setattr(pf, "API_KEY", "k")
    monkeypatch.setattr(pf, "API_SECRET", "s")
    monkeypatch.setattr(
        pf,
        "load_state",
        lambda: {
            "BTC/USDT:USDT": Position(
                symbol="BTC/USDT:USDT", side="long", entry=100, sl=98, tp=106, size=1.0
            )
        },
    )
    broker = MockBroker(positions={"BTC/USDT:USDT": {"side": "long", "contracts": 1.0}})
    results = run_preflight(broker, symbols=["BTC/USDT:USDT"])
    assert _result(results, "no_stuck_positions").passed


def test_require_credentials_false_skips(monkeypatch):
    monkeypatch.setattr(pf, "API_KEY", "")
    results = run_preflight(MockBroker(), symbols=["BTC/USDT:USDT"], require_credentials=False)
    assert _result(results, "api_credentials").passed  # skipped → non-critical pass


def test_assert_preflight_raises_on_critical(monkeypatch):
    monkeypatch.setattr(pf, "API_KEY", "")
    monkeypatch.setattr(pf, "API_SECRET", "")
    with pytest.raises(PreflightError):
        assert_preflight(MockBroker(equity=0.0), symbols=["BTC/USDT:USDT"])


def test_assert_preflight_passes(monkeypatch):
    monkeypatch.setattr(pf, "API_KEY", "k")
    monkeypatch.setattr(pf, "API_SECRET", "s")
    results = assert_preflight(MockBroker(equity=5_000.0), symbols=["BTC/USDT:USDT"])
    assert all(r.passed for r in results if r.critical)


# ── failure / edge branches ──────────────────────────────────────────────────


class _RaiseGetPosBroker(MockBroker):
    def get_position(self, sym):
        raise RuntimeError("position api down")


def test_load_state_failure_degrades_to_empty(monkeypatch):
    monkeypatch.setattr(pf, "API_KEY", "k")
    monkeypatch.setattr(pf, "API_SECRET", "s")

    def boom():
        raise RuntimeError("state io")

    monkeypatch.setattr(pf, "load_state", boom)
    results = run_preflight(MockBroker(equity=5_000.0), symbols=["BTC/USDT:USDT"])
    # No crash; empty local + flat exchange → stuck-position check passes.
    assert _result(results, "no_stuck_positions").passed


def test_position_query_failure_fails_stuck_check(monkeypatch):
    monkeypatch.setattr(pf, "API_KEY", "k")
    monkeypatch.setattr(pf, "API_SECRET", "s")
    results = run_preflight(_RaiseGetPosBroker(equity=5_000.0), symbols=["BTC/USDT:USDT"])
    r = _result(results, "no_stuck_positions")
    assert not r.passed and "could not query positions" in r.detail


def test_config_errors_fail_risk_limits(monkeypatch):
    monkeypatch.setattr(pf, "API_KEY", "k")
    monkeypatch.setattr(pf, "API_SECRET", "s")
    monkeypatch.setattr(pf, "validate_config", lambda s, r: ["ERROR: bad knob", "WARNING: meh"])
    results = run_preflight(MockBroker(equity=5_000.0), symbols=["BTC/USDT:USDT"])
    r = _result(results, "risk_limits")
    assert not r.passed and "config error" in r.detail


def test_config_warnings_noted_but_pass(monkeypatch):
    monkeypatch.setattr(pf, "API_KEY", "k")
    monkeypatch.setattr(pf, "API_SECRET", "s")
    monkeypatch.setattr(pf, "validate_config", lambda s, r: ["WARNING: tune this"])
    results = run_preflight(MockBroker(equity=5_000.0), symbols=["BTC/USDT:USDT"])
    r = _result(results, "risk_limits")
    assert r.passed and "warning" in r.detail


def test_implausible_risk_knobs_flagged(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(pf, "API_KEY", "k")
    monkeypatch.setattr(pf, "API_SECRET", "s")
    monkeypatch.setattr(pf, "validate_config", lambda s, r: [])  # isolate the sanity check
    bad = SimpleNamespace(risk_per_trade=0.0, max_open_trades=0, max_total_dd=0.0, min_rrr=0.0)
    results = run_preflight(
        MockBroker(equity=5_000.0), symbols=["BTC/USDT:USDT"], risk=bad, strategy=None
    )
    r = _result(results, "risk_limits_sane")
    assert not r.passed
    for token in ("risk_per_trade", "max_open_trades", "max_total_dd", "min_rrr"):
        assert token in r.detail


def test_assert_preflight_logs_noncritical_warning(monkeypatch):
    # A non-critical failed check is logged as a WARN and does NOT abort start.
    crafted = [
        pf.CheckResult("ok_one", True, "fine"),
        pf.CheckResult("soft", False, "non-critical issue", critical=False),
    ]
    monkeypatch.setattr(pf, "run_preflight", lambda broker, **kw: crafted)
    out = assert_preflight(MockBroker())
    assert out == crafted  # no critical failure → no raise


# --------------------------------------------------------------------------- #
# UNKNOWN exchange state must FAIL the stuck-position gate, not pass it.
# Regression: get_position returns None on API error → false green (cf #175/#250).
# --------------------------------------------------------------------------- #
from execution.broker import PositionQuery, PositionStatus  # noqa: E402


class _UnknownStateBroker(MockBroker):
    def get_position_state(self, sym):
        return PositionQuery(PositionStatus.UNKNOWN, error="position api flaky")

    def get_position(self, sym):  # pragma: no cover - must not be used
        raise AssertionError("get_position must not be used when get_position_state exists")


def test_unknown_position_state_fails_stuck_check(monkeypatch):
    monkeypatch.setattr(pf, "API_KEY", "k")
    monkeypatch.setattr(pf, "API_SECRET", "s")
    results = run_preflight(_UnknownStateBroker(equity=5_000.0), symbols=["BTC/USDT:USDT"])
    r = _result(results, "no_stuck_positions")
    assert not r.passed and "unreadable" in r.detail
