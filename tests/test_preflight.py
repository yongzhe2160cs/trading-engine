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
    results = run_preflight(MockBroker(equity=50.0), symbols=["BTC/USDT:USDT"],
                            min_balance=100.0)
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
    monkeypatch.setattr(pf, "load_state",
                        lambda: {"BTC/USDT:USDT": Position(
                            symbol="BTC/USDT:USDT", side="long",
                            entry=100, sl=98, tp=106, size=1.0)})
    broker = MockBroker(positions={"BTC/USDT:USDT": {"side": "long", "contracts": 1.0}})
    results = run_preflight(broker, symbols=["BTC/USDT:USDT"])
    assert _result(results, "no_stuck_positions").passed


def test_require_credentials_false_skips(monkeypatch):
    monkeypatch.setattr(pf, "API_KEY", "")
    results = run_preflight(MockBroker(), symbols=["BTC/USDT:USDT"],
                            require_credentials=False)
    assert _result(results, "api_credentials").passed   # skipped → non-critical pass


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
