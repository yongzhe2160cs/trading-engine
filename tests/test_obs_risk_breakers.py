"""Structured-event coverage for risk/manager.py circuit breakers.

Asserts the latching daily-loss and max-drawdown breaker trips emit one
``breaker_tripped`` event each (and only once, since ``_halted`` short-circuits
subsequent calls), that the soft per-call gates stay silent, and that resume()
emits ``breaker_resumed`` only when it actually clears a halt.
"""

from __future__ import annotations

import dataclasses
import importlib

import pytest

from config.settings import RiskParams
from risk.manager import RiskManager


@pytest.fixture
def obs(tmp_path, monkeypatch):
    monkeypatch.setenv("OBS_LOG_FILE", str(tmp_path / "events.jsonl"))
    import utils.obs_log as obs_log

    importlib.reload(obs_log)
    return obs_log


def _rm(**overrides) -> RiskManager:
    params = dataclasses.replace(RiskParams(), **overrides)
    rm = RiskManager(params=params)
    rm.update_equity(10_000.0)
    return rm


def test_daily_loss_breaker_emits_once(obs):
    rm = _rm(max_daily_loss=0.05)
    rm.update_equity(10_000.0)  # sets day-start reference
    rm.equity = 9_000.0  # -10% > 5% limit

    ok, reason = rm.can_trade()
    assert not ok and reason == "daily loss limit"
    # Call again — _halted short-circuits to "manual halt", no second event.
    rm.can_trade()

    tripped = obs.read_events(component="risk", event="breaker_tripped")
    assert len(tripped) == 1
    assert tripped[0]["reason"] == "daily loss limit"
    assert tripped[0]["level"] == "critical"
    assert tripped[0]["daily_loss"] == pytest.approx(-0.1, abs=1e-6)


def test_max_drawdown_breaker_emits(obs):
    rm = _rm(max_total_dd=0.10, max_daily_loss=0.99)
    rm.update_equity(10_000.0)  # peak
    rm.equity = 8_000.0  # -20% drawdown > 10% limit

    ok, reason = rm.can_trade()
    assert not ok and reason == "max drawdown"
    tripped = obs.read_events(component="risk", event="breaker_tripped")
    assert len(tripped) == 1
    assert tripped[0]["reason"] == "max drawdown"
    assert tripped[0]["drawdown"] == pytest.approx(0.2, abs=1e-6)


def test_clean_state_emits_nothing(obs):
    rm = _rm(max_daily_loss=0.05, max_total_dd=0.10)
    ok, _ = rm.can_trade()
    assert ok
    assert obs.read_events(component="risk") == []


def test_resume_emits_only_when_clearing_halt(obs):
    rm = _rm(max_daily_loss=0.05)
    rm.update_equity(10_000.0)
    rm.equity = 9_000.0
    rm.can_trade()  # trips + halts

    rm.resume()
    resumed = obs.read_events(component="risk", event="breaker_resumed")
    assert len(resumed) == 1

    # A second resume on already-running state emits nothing more.
    rm.resume()
    assert len(obs.read_events(component="risk", event="breaker_resumed")) == 1
