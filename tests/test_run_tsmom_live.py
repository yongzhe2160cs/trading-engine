"""Tests for run_tsmom_live.py — the one-shot live TSMOM trader launcher.

Covers the live-execution safety guard and every pre-trade refusal gate
(incomplete book, stale data, failed deploy gate, non-positive equity) plus the
dry-run success path. Broker/trader/gate are stubbed — no ccxt, no real gate."""

from __future__ import annotations

import sys

import pandas as pd
import pytest

import run_tsmom_live as rtl


def _book(ts_end, n=3):
    idx = pd.date_range(ts_end - pd.Timedelta(hours=n - 1), periods=n, freq="1h")
    df = pd.DataFrame({"close": range(1, n + 1)}, index=idx)
    return {s: df for s in rtl.MAJORS}


def _broker_with_equity(eq):
    class _B:
        def __init__(self, testnet=True):
            pass

        def get_equity(self):
            return eq

    return _B


def test_main_refuses_mainnet_without_confirm(monkeypatch):
    def _no_broker(**k):
        raise AssertionError("broker must not be built when the guard trips")

    monkeypatch.setattr(rtl, "Broker", _no_broker)
    monkeypatch.setattr(sys, "argv", ["run", "--execute", "--mainnet"])
    assert rtl.main() == 2


def test_main_incomplete_book_returns_1(monkeypatch):
    monkeypatch.setattr(rtl, "load_multiple_csv", lambda d, s, tf: {"BTC_USDT_USDT": 1})
    monkeypatch.setattr(sys, "argv", ["run"])
    assert rtl.main() == 1


def test_main_stale_data_returns_1(monkeypatch):
    monkeypatch.setattr(
        rtl, "load_multiple_csv", lambda d, s, tf: _book(pd.Timestamp("2020-01-01", tz="UTC"))
    )
    monkeypatch.setattr(sys, "argv", ["run"])
    assert rtl.main() == 1


def test_main_gate_failure_returns_1(monkeypatch):
    monkeypatch.setattr(
        rtl, "load_multiple_csv", lambda d, s, tf: _book(pd.Timestamp.now(tz="UTC"))
    )
    monkeypatch.setattr(rtl, "deploy_gate", lambda data, params, n_boot: {"passed": False})
    monkeypatch.setattr(sys, "argv", ["run"])
    assert rtl.main() == 1


def test_main_nonpositive_equity_returns_1(monkeypatch):
    monkeypatch.setattr(
        rtl, "load_multiple_csv", lambda d, s, tf: _book(pd.Timestamp.now(tz="UTC"))
    )
    monkeypatch.setattr(rtl, "deploy_gate", lambda data, params, n_boot: {"passed": True})
    monkeypatch.setattr(rtl, "Broker", _broker_with_equity(0.0))
    monkeypatch.setattr(sys, "argv", ["run"])
    assert rtl.main() == 1


def test_main_dry_run_success_returns_0(monkeypatch):
    monkeypatch.setattr(
        rtl, "load_multiple_csv", lambda d, s, tf: _book(pd.Timestamp.now(tz="UTC"))
    )
    monkeypatch.setattr(rtl, "deploy_gate", lambda data, params, n_boot: {"passed": True})
    monkeypatch.setattr(rtl, "Broker", _broker_with_equity(10_000.0))

    class _FakeTrader:
        last_risk_scale = 1.0

        def __init__(self, *a, **k):
            self.kw = k

        def rebalance(self, data, equity):
            return []

    monkeypatch.setattr(rtl, "TsmomTrader", _FakeTrader)
    monkeypatch.setattr(sys, "argv", ["run", "--sizing-mode", "risk-parity"])
    assert rtl.main() == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
