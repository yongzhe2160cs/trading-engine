"""Tests for run_tsmom_daemon.py — the live TSMOM daemon launcher.

Covers the live-execution safety guard, the data-provider freshness checks, the
deploy-gate wrapper, and the --once wiring. Broker/daemon are stubbed so nothing
touches ccxt or runs a real gate."""

from __future__ import annotations

import sys

import pandas as pd
import pytest

import run_tsmom_daemon as rtd

# ── live-execution safety guard ──────────────────────────────────────────────


def test_main_refuses_mainnet_execution_without_confirmation(monkeypatch):
    # --execute --mainnet without "--confirm-live YES" must bail with code 2
    # BEFORE any broker is constructed (no ccxt, no orders).
    def _no_broker(*a, **k):
        raise AssertionError("broker must not be built when the guard trips")

    monkeypatch.setattr(rtd, "Broker", _no_broker)
    monkeypatch.setattr(sys, "argv", ["run", "--execute", "--mainnet"])
    assert rtd.main() == 2


# ── make_data_provider freshness / completeness ──────────────────────────────


def _book(ts_end, n=3):
    idx = pd.date_range(ts_end - pd.Timedelta(hours=n - 1), periods=n, freq="1h")
    df = pd.DataFrame({"close": range(1, n + 1)}, index=idx)
    return {s: df for s in rtd.MAJORS}


def test_data_provider_rejects_incomplete_book(monkeypatch):
    monkeypatch.setattr(rtd, "load_multiple_csv", lambda d, s, tf: {"BTC_USDT_USDT": 1})
    with pytest.raises(RuntimeError, match="Need cached"):
        rtd.make_data_provider("dir", 2.0)()


def test_data_provider_rejects_stale_data(monkeypatch):
    stale = _book(pd.Timestamp("2020-01-01", tz="UTC"))
    monkeypatch.setattr(rtd, "load_multiple_csv", lambda d, s, tf: stale)
    with pytest.raises(RuntimeError, match="Stale"):
        rtd.make_data_provider("dir", 2.0)()


def test_data_provider_returns_fresh_book(monkeypatch):
    fresh = _book(pd.Timestamp.now(tz="UTC"))
    monkeypatch.setattr(rtd, "load_multiple_csv", lambda d, s, tf: fresh)
    out = rtd.make_data_provider("dir", 2.0)()
    assert set(out) == set(rtd.MAJORS)


# ── make_gate ────────────────────────────────────────────────────────────────


def test_make_gate_reflects_deploy_gate_verdict(monkeypatch):
    monkeypatch.setattr(rtd, "deploy_gate", lambda data, params, n_boot: {"passed": True})
    assert rtd.make_gate(50)({"x": 1})[0] is True
    monkeypatch.setattr(rtd, "deploy_gate", lambda data, params, n_boot: {"passed": False})
    ok, reason = rtd.make_gate(50)({"x": 1})
    assert ok is False and reason


# ── --once wiring ────────────────────────────────────────────────────────────


def test_main_once_runs_a_single_rebalance(monkeypatch):
    monkeypatch.setattr(rtd, "Broker", lambda testnet: object())
    captured = {}

    class _FakeDaemon:
        def __init__(self, *a, **k):
            captured.update(k)

        def rebalance_once(self):
            return {"executed": False, "orders": [], "reason": "dry"}

    monkeypatch.setattr(rtd, "TsmomDaemon", _FakeDaemon)
    monkeypatch.setattr(sys, "argv", ["run", "--once", "--no-gate", "--sizing-mode", "mvo"])
    assert rtd.main() == 0
    assert captured["sizing_mode"] == "mvo"
    assert captured["pre_trade_check"] is None  # --no-gate


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
