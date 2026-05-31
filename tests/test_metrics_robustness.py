"""Robustness / edge-branch tests for live/metrics.py.

The recorder's contract is that a metrics hiccup must NEVER break the trading
loop, so every DB call is guarded. test_metrics.py covers the happy path; this
file pins the swallow-and-degrade branches (DB init/persist/read failures), the
singleton builder, and the live-trader integration edges (exchange-derived
notional, funding-API errors, baseline read).
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

import live.metrics as metrics_mod
from live.metrics import (
    MetricsRecorder,
    _position_notional_and_pnl,
    get_recorder,
    record_from_trader,
)
from risk.manager import Position

T0 = 1_700_000_000.0


def _rec(tmp_path, **kw):
    return MetricsRecorder(db_path=tmp_path / "m.db", breakeven_bps=0.7, alert_overshoot=0.2, **kw)


def _broken_connect(*a, **k):
    raise RuntimeError("db unavailable")


# ── swallow-and-degrade DB branches ─────────────────────────────────────────


def test_init_db_failure_is_swallowed(tmp_path, monkeypatch):
    rec = _rec(tmp_path)
    monkeypatch.setattr(rec, "_connect", _broken_connect)
    rec._init_db()  # must not raise


def test_persist_failure_is_swallowed(tmp_path, monkeypatch):
    rec = _rec(tmp_path)
    monkeypatch.setattr(rec, "_connect", _broken_connect)
    snap = rec.record(equity=10_000.0, now=T0)  # _persist swallows the error
    assert snap["equity"] == 10_000.0  # record still returns its snapshot


def test_latest_read_failure_returns_none(tmp_path, monkeypatch):
    rec = _rec(tmp_path)
    rec.record(equity=10_000.0, now=T0)
    monkeypatch.setattr(rec, "_connect", _broken_connect)
    assert rec.latest() is None


def test_equity_curve_read_failure_returns_empty(tmp_path, monkeypatch):
    rec = _rec(tmp_path)
    rec.record(equity=10_000.0, now=T0)
    monkeypatch.setattr(rec, "_connect", _broken_connect)
    assert rec.equity_curve(days=30, now=T0) == []


# ── funding alert: alerter present but without the method ────────────────────


def test_alert_skipped_when_alerter_lacks_method(tmp_path):
    rec = _rec(tmp_path, alerter=object())  # no alert_funding_breakeven
    rec._cum_breakeven = 1.0
    rec._cum_funding = 100.0  # overshoot far past the threshold
    assert rec._maybe_alert_funding() is False


# ── per-leg funding split when total notional is zero ───────────────────────


def test_zero_notional_leg_funding_is_zero(tmp_path):
    rec = _rec(tmp_path)
    rec.record(
        equity=10_000.0,
        funding_paid=5.0,
        positions=[{"symbol": "X", "side": "long", "notional": 0.0, "hours_held": 1.0}],
        now=T0,
    )
    with rec._connect() as conn:
        row = conn.execute("SELECT funding_paid FROM position_funding WHERE symbol='X'").fetchone()
    assert row["funding_paid"] == 0.0  # no notional to pro-rate against → 0


# ── module singleton ─────────────────────────────────────────────────────────


def test_get_recorder_builds_once_and_caches(monkeypatch):
    built: list = []

    class _Fake:
        def __init__(self):
            built.append(self)

    monkeypatch.setattr(metrics_mod, "MetricsRecorder", _Fake)
    monkeypatch.setattr(metrics_mod, "_recorder", None)
    a = get_recorder()
    b = get_recorder()
    assert a is b
    assert len(built) == 1  # singleton built exactly once


# ── _position_notional_and_pnl ───────────────────────────────────────────────


class _Pos:
    entry = 100.0
    size = 2.0


def _state(position):
    class _R:
        pass

    r = _R()
    r.position = position
    return r


def test_notional_from_contracts_and_markprice():
    # No explicit notional → derive from contracts * markPrice; adopt upnl.
    class _Broker:
        def get_position_state(self, sym):
            return _state({"contracts": 3.0, "markPrice": 50.0, "unrealizedPnl": 7.0})

    n, upnl = _position_notional_and_pnl(_Broker(), "X", _Pos())
    assert n == pytest.approx(150.0)
    assert upnl == pytest.approx(7.0)


def test_notional_falls_back_when_state_query_raises():
    class _Broker:
        def get_position_state(self, sym):
            raise RuntimeError("position api down")

    n, upnl = _position_notional_and_pnl(_Broker(), "X", _Pos())
    assert n == pytest.approx(200.0)  # fallback to entry * size
    assert upnl == 0.0


# ── record_from_trader integration edges ─────────────────────────────────────


class _Risk:
    def __init__(self, equity, positions):
        self.equity = equity
        self.open_positions = positions
        self._peak_equity = equity


class _Trader:
    def __init__(self, risk, broker):
        self.risk = risk
        self.broker = broker


def test_record_from_trader_swallows_funding_error_uses_history_baseline(tmp_path):
    # A prior snapshot establishes both _last_epoch (→ since_ms) and the first
    # recorded equity (→ baseline). A funding-API error degrades the leg's
    # funding to None without breaking the record.
    rec = _rec(tmp_path)
    rec.record(equity=10_000.0, now=T0)  # history + _last_epoch

    class _Broker:
        def fetch_funding_paid(self, sym, since_ms):
            raise RuntimeError("funding api down")

    pos = Position(
        symbol="BTC/USDT:USDT",
        side="long",
        entry=100.0,
        sl=98.0,
        tp=106.0,
        size=1.0,
        entry_time=datetime(2026, 5, 30, tzinfo=timezone.utc),
    )
    risk = _Risk(10_500.0, {"BTC/USDT:USDT": pos})
    snap = record_from_trader(rec, _Trader(risk, _Broker()), now=T0 + 3600)
    assert snap["open_positions"] == 1
    assert snap["funding_paid"] == 0.0  # funding error → no funding counted


def test_record_from_trader_baseline_read_failure_uses_peak(tmp_path, monkeypatch):
    rec = _rec(tmp_path)
    rec.record(equity=10_000.0, now=T0)
    monkeypatch.setattr(rec, "_connect", _broken_connect)  # baseline read raises
    risk = _Risk(11_000.0, {})

    class _Broker:
        pass

    snap = record_from_trader(rec, _Trader(risk, _Broker()), now=T0 + 3600)
    assert snap["equity"] == 11_000.0  # still records despite the read failure


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
