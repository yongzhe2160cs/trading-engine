"""
Tests for live/metrics.py — the SQLite equity/PnL/funding recorder, the
break-even accrual + alert, persistence across restarts, the query helpers, the
live-trader integration, and the broker funding-sign convention.

All time is injected (no wall clock) and the alerter is a capturing fake (no
network), so the suite is deterministic and offline.
"""

from datetime import datetime, timezone

import pytest

from live.metrics import MetricsRecorder, record_from_trader
from execution.broker import Broker
from risk.manager import Position


# ── fakes ────────────────────────────────────────────────────────────────────
class FakeAlerter:
    def __init__(self):
        self.calls = []

    def alert_funding_breakeven(self, cumulative, breakeven, overshoot):
        self.calls.append((cumulative, breakeven, overshoot))
        return True


def make_recorder(tmp_path, alerter=None, breakeven_bps=0.7, overshoot=0.20):
    return MetricsRecorder(
        db_path=tmp_path / "metrics.db",
        breakeven_bps=breakeven_bps,
        alert_overshoot=overshoot,
        alerter=alerter,
    )


T0 = 1_700_000_000.0  # fixed reference epoch
H8 = 8 * 3600.0


# ── basic recording ────────────────────────────────────────────────────────────
def test_record_writes_and_reads_back(tmp_path):
    rec = make_recorder(tmp_path)
    snap = rec.record(equity=10_000.0, open_pnl=12.0, realized_pnl=34.0, now=T0)
    assert snap["equity"] == 10_000.0
    assert snap["open_positions"] == 0
    last = rec.latest()
    assert last is not None
    assert last["equity"] == 10_000.0
    assert last["open_pnl"] == 12.0


def test_first_record_accrues_no_breakeven(tmp_path):
    rec = make_recorder(tmp_path)
    snap = rec.record(equity=10_000.0, positions=[{"notional": 10_000.0}], now=T0)
    # No prior interval → break-even budget stays zero on the very first record.
    assert snap["breakeven_funding"] == 0.0


def test_breakeven_accrues_over_time(tmp_path):
    rec = make_recorder(tmp_path)
    rec.record(equity=10_000.0, positions=[{"notional": 10_000.0}], now=T0)
    snap = rec.record(equity=10_000.0, positions=[{"notional": 10_000.0}], now=T0 + H8)
    # 10_000 notional * 0.7bp * (8h / 8h) = 0.7 USDT budget for the interval.
    assert snap["breakeven_funding"] == pytest.approx(0.7, rel=1e-9)


def test_breakeven_scales_with_notional_and_hours(tmp_path):
    rec = make_recorder(tmp_path)
    rec.record(equity=10_000.0, positions=[{"notional": 20_000.0}], now=T0)
    snap = rec.record(equity=10_000.0, positions=[{"notional": 20_000.0}], now=T0 + 2 * H8)
    # 20_000 * 0.7bp * (16h / 8h) = 2.8 USDT.
    assert snap["breakeven_funding"] == pytest.approx(2.8, rel=1e-9)


def test_cumulative_funding_accumulates(tmp_path):
    rec = make_recorder(tmp_path)
    rec.record(equity=10_000.0, funding_paid=0.3, now=T0)
    snap = rec.record(equity=10_000.0, funding_paid=0.4, now=T0 + H8)
    assert snap["cumulative_funding"] == pytest.approx(0.7, rel=1e-9)


# ── funding status ───────────────────────────────────────────────────────────
def test_funding_status_green_under_breakeven(tmp_path):
    rec = make_recorder(tmp_path)
    rec.record(equity=10_000.0, positions=[{"notional": 10_000.0}], now=T0)
    # 8h later budget=0.7; funding paid only 0.5 → green.
    rec.record(
        equity=10_000.0,
        funding_paid=0.5,
        positions=[{"notional": 10_000.0}],
        now=T0 + H8,
    )
    st = rec.funding_status()
    assert st["status"] == "green"
    assert st["over_breakeven"] is False
    assert st["ratio"] == pytest.approx(0.5 / 0.7, rel=1e-9)


def test_funding_status_red_over_breakeven(tmp_path):
    rec = make_recorder(tmp_path)
    rec.record(equity=10_000.0, positions=[{"notional": 10_000.0}], now=T0)
    rec.record(
        equity=10_000.0,
        funding_paid=1.0,  # > 0.7 budget
        positions=[{"notional": 10_000.0}],
        now=T0 + H8,
    )
    st = rec.funding_status()
    assert st["status"] == "red"
    assert st["over_breakeven"] is True


# ── alert ────────────────────────────────────────────────────────────────────
def test_funding_alert_fires_past_overshoot(tmp_path):
    alerter = FakeAlerter()
    rec = make_recorder(tmp_path, alerter=alerter)
    rec.record(equity=10_000.0, positions=[{"notional": 10_000.0}], now=T0)
    # budget=0.7, funding=1.0 → overshoot 0.428 > 0.20 → alert.
    rec.record(
        equity=10_000.0,
        funding_paid=1.0,
        positions=[{"notional": 10_000.0}],
        now=T0 + H8,
    )
    assert len(alerter.calls) == 1
    cum, budget, overshoot = alerter.calls[0]
    assert cum == pytest.approx(1.0)
    assert budget == pytest.approx(0.7)
    assert overshoot == pytest.approx((1.0 - 0.7) / 0.7, rel=1e-9)


def test_no_alert_when_within_overshoot(tmp_path):
    alerter = FakeAlerter()
    rec = make_recorder(tmp_path, alerter=alerter)
    rec.record(equity=10_000.0, positions=[{"notional": 10_000.0}], now=T0)
    # budget=0.7, funding=0.8 → overshoot 0.143 < 0.20 → no alert.
    rec.record(
        equity=10_000.0,
        funding_paid=0.8,
        positions=[{"notional": 10_000.0}],
        now=T0 + H8,
    )
    assert alerter.calls == []


# ── persistence across restart ────────────────────────────────────────────────
def test_resumes_cumulative_after_restart(tmp_path):
    rec = make_recorder(tmp_path)
    rec.record(equity=10_000.0, positions=[{"notional": 10_000.0}], now=T0)
    rec.record(
        equity=10_000.0,
        funding_paid=0.5,
        positions=[{"notional": 10_000.0}],
        now=T0 + H8,
    )
    # A fresh recorder over the same DB picks up cum funding + last epoch.
    rec2 = make_recorder(tmp_path)
    assert rec2._cum_funding == pytest.approx(0.5)
    assert rec2._cum_breakeven == pytest.approx(0.7)
    assert rec2._last_epoch == pytest.approx(T0 + H8)
    # Continuing accrues from where we left off rather than resetting.
    snap = rec2.record(
        equity=10_000.0,
        funding_paid=0.2,
        positions=[{"notional": 10_000.0}],
        now=T0 + 2 * H8,
    )
    assert snap["cumulative_funding"] == pytest.approx(0.7)
    assert snap["breakeven_funding"] == pytest.approx(1.4)


# ── equity curve windowing ─────────────────────────────────────────────────────
def test_equity_curve_windows_to_days(tmp_path):
    rec = make_recorder(tmp_path)
    now = T0 + 100 * 86400.0
    rec.record(equity=9_000.0, now=now - 40 * 86400.0)  # outside 30d
    rec.record(equity=10_000.0, now=now - 10 * 86400.0)  # inside
    rec.record(equity=11_000.0, now=now - 1 * 86400.0)  # inside
    curve = rec.equity_curve(days=30, now=now)
    assert [r["equity"] for r in curve] == [10_000.0, 11_000.0]  # oldest-first


# ── per-position funding rows ───────────────────────────────────────────────────
def test_position_funding_rows_prorata(tmp_path):
    rec = make_recorder(tmp_path)
    rec.record(equity=10_000.0, now=T0)  # establish interval clock
    rec.record(
        equity=10_000.0,
        funding_paid=1.0,
        positions=[
            {"symbol": "BTC/USDT", "side": "long", "notional": 30_000.0, "hours_held": 8.0},
            {"symbol": "ETH/USDT", "side": "short", "notional": 10_000.0, "hours_held": 8.0},
        ],
        now=T0 + H8,
    )
    import sqlite3

    conn = sqlite3.connect(str(tmp_path / "metrics.db"))
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT symbol, funding_paid, breakeven FROM position_funding ORDER BY symbol"
    ).fetchall()
    conn.close()
    by_sym = {r["symbol"]: r for r in rows}
    # Pro-rata split of the 1.0 interval funding by notional (3:1).
    assert by_sym["BTC/USDT"]["funding_paid"] == pytest.approx(0.75, rel=1e-9)
    assert by_sym["ETH/USDT"]["funding_paid"] == pytest.approx(0.25, rel=1e-9)
    # Per-leg break-even budget = notional * 0.7bp * 8h/8h.
    assert by_sym["BTC/USDT"]["breakeven"] == pytest.approx(30_000 * 0.7e-4, rel=1e-9)


def test_position_funding_itemised_overrides_prorata(tmp_path):
    rec = make_recorder(tmp_path)
    rec.record(equity=10_000.0, now=T0)
    rec.record(
        equity=10_000.0,
        funding_paid=1.0,
        positions=[
            {"symbol": "BTC/USDT", "side": "long", "notional": 30_000.0, "funding_paid": 0.9},
        ],
        now=T0 + H8,
    )
    import sqlite3

    conn = sqlite3.connect(str(tmp_path / "metrics.db"))
    conn.row_factory = sqlite3.Row
    row = conn.execute("SELECT funding_paid FROM position_funding").fetchone()
    conn.close()
    assert row["funding_paid"] == pytest.approx(0.9)


# ── live-trader integration ─────────────────────────────────────────────────────
class _FakeRisk:
    def __init__(self, equity, positions):
        self.equity = equity
        self._peak_equity = equity
        self.open_positions = positions


class _FakeBrokerNoFunding:
    """Mock without get_position_state / fetch_funding_paid (like test mocks)."""


class _FakeTrader:
    def __init__(self, risk, broker):
        self.risk = risk
        self.broker = broker


def test_record_from_trader_falls_back_to_local_state(tmp_path):
    pos = Position(
        symbol="BTC/USDT",
        side="long",
        entry=100.0,
        sl=95.0,
        tp=110.0,
        size=10.0,
        entry_time=datetime(2024, 1, 1, tzinfo=timezone.utc),
    )
    trader = _FakeTrader(
        _FakeRisk(equity=10_500.0, positions={"BTC/USDT": pos}),
        _FakeBrokerNoFunding(),
    )
    rec = make_recorder(tmp_path)
    snap = record_from_trader(rec, trader, now=T0)
    assert snap["equity"] == 10_500.0
    assert snap["open_positions"] == 1
    # No exchange position report → open_pnl falls back to 0; realised = residual.
    assert snap["open_pnl"] == 0.0
    # Funding can't be fetched from the bare mock → zero.
    assert snap["funding_paid"] == 0.0


def test_record_from_trader_uses_exchange_pnl_and_funding(tmp_path):
    class _StateBroker:
        def get_position_state(self, symbol):
            from execution.broker import PositionQuery, PositionStatus

            return PositionQuery(
                PositionStatus.OPEN,
                position={"notional": 1000.0, "unrealizedPnl": 25.0},
            )

        def fetch_funding_paid(self, symbol, since_ms=None):
            return 0.15

    pos = Position(
        symbol="ETH/USDT",
        side="short",
        entry=50.0,
        sl=55.0,
        tp=40.0,
        size=20.0,
        entry_time=datetime(2024, 1, 1, tzinfo=timezone.utc),
    )
    trader = _FakeTrader(
        _FakeRisk(equity=10_025.0, positions={"ETH/USDT": pos}),
        _StateBroker(),
    )
    rec = make_recorder(tmp_path)
    snap = record_from_trader(rec, trader, now=T0)
    assert snap["open_pnl"] == 25.0
    assert snap["funding_paid"] == pytest.approx(0.15)


# ── broker funding sign convention ──────────────────────────────────────────────
def test_broker_fetch_funding_paid_sign_flip():
    """Bybit reports paid funding as a negative cash-flow; we surface it positive."""

    class _FakeExchange:
        def fetch_funding_history(self, symbol, since=None):
            return [{"amount": -0.5}, {"amount": -0.2}, {"amount": 0.1}]

    broker = object.__new__(Broker)  # bypass ccxt-dependent __init__
    broker.ex = _FakeExchange()
    # paid = -(-0.5) + -(-0.2) + -(0.1) = 0.6
    assert broker.fetch_funding_paid("BTC/USDT") == pytest.approx(0.6)


def test_broker_fetch_funding_paid_handles_errors():
    class _BoomExchange:
        def fetch_funding_history(self, symbol, since=None):
            raise RuntimeError("exchange down")

    broker = object.__new__(Broker)
    broker.ex = _BoomExchange()
    assert broker.fetch_funding_paid("BTC/USDT") == 0.0
