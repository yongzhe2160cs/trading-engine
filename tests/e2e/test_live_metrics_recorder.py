"""
E2E #9 — Live metrics recording → equity curve & funding break-even.

The dashboard's ``/api/metrics/live`` and ``/metrics`` endpoints are thin
read-views over ``live.metrics.MetricsRecorder``. This test drives the recorder
directly (its own temp SQLite DB, injected clock) — no FastAPI, no network — to
prove the underlying time-series + funding break-even logic the endpoints serve:

  * recorded snapshots come back as an ordered equity curve,
  * the funding break-even budget accrues from open-position notional over time,
  * the green/red verdict flips correctly when funding runs past the budget.
"""

from __future__ import annotations

from live.metrics import MetricsRecorder


def _rec(tmp_path):
    return MetricsRecorder(db_path=tmp_path / "metrics.db")


def test_equity_curve_round_trips_ordered(tmp_path):
    rec = _rec(tmp_path)
    t0 = 1_700_000_000.0
    rec.record(equity=10_000.0, realized_pnl=0.0, now=t0)
    rec.record(equity=10_150.0, realized_pnl=150.0, now=t0 + 3600)
    rec.record(equity=10_090.0, realized_pnl=90.0, now=t0 + 7200)

    curve = rec.equity_curve(days=30, now=t0 + 7200)
    assert len(curve) == 3
    # Oldest first, monotonic in epoch.
    epochs = [r["epoch"] for r in curve]
    assert epochs == sorted(epochs)
    assert [round(r["equity"], 2) for r in curve] == [10_000.0, 10_150.0, 10_090.0]
    assert curve[-1]["realized_pnl"] == 90.0


def test_equity_curve_respects_window(tmp_path):
    rec = _rec(tmp_path)
    now = 1_700_000_000.0
    rec.record(equity=9_000.0, now=now - 40 * 86400)  # 40 days ago — outside 30d
    rec.record(equity=10_000.0, now=now - 1 * 86400)  # yesterday — inside
    curve = rec.equity_curve(days=30, now=now)
    assert len(curve) == 1
    assert round(curve[0]["equity"], 2) == 10_000.0


def test_funding_breakeven_green_when_under_budget(tmp_path):
    rec = _rec(tmp_path)
    t0 = 1_700_000_000.0
    pos = [{"symbol": "BTC/USDT:USDT", "side": "long", "notional": 100_000.0}]
    # First record seeds the clock (no accrual); second, 8h later, accrues budget.
    rec.record(equity=10_000.0, funding_paid=0.0, positions=pos, now=t0)
    rec.record(equity=10_000.0, funding_paid=0.0, positions=pos, now=t0 + 8 * 3600)

    status = rec.funding_status()
    assert status["breakeven_funding"] > 0  # budget accrued from notional×time
    assert status["cumulative_funding"] == 0.0
    assert status["over_breakeven"] is False
    assert status["status"] == "green"


def test_funding_breakeven_red_when_over_budget(tmp_path):
    rec = _rec(tmp_path)
    t0 = 1_700_000_000.0
    pos = [{"symbol": "BTC/USDT:USDT", "side": "long", "notional": 100_000.0}]
    rec.record(equity=10_000.0, funding_paid=0.0, positions=pos, now=t0)
    # A large funding settlement blows past the modest break-even budget.
    rec.record(equity=9_500.0, funding_paid=5_000.0, positions=pos, now=t0 + 8 * 3600)

    status = rec.funding_status()
    assert status["cumulative_funding"] == 5_000.0
    assert status["cumulative_funding"] > status["breakeven_funding"]
    assert status["over_breakeven"] is True
    assert status["status"] == "red"


def test_latest_reflects_last_snapshot(tmp_path):
    rec = _rec(tmp_path)
    t0 = 1_700_000_000.0
    rec.record(equity=10_000.0, open_pnl=10.0, now=t0)
    rec.record(equity=10_500.0, open_pnl=42.0, now=t0 + 3600)
    last = rec.latest()
    assert last is not None
    assert round(last["equity"], 2) == 10_500.0
    assert last["open_pnl"] == 42.0
