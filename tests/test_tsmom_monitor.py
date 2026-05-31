"""Tests for the TSMOM daemon health monitor (live/tsmom_monitor.py).

The monitor is read-only: it inspects the daemon's heartbeat + persisted book
and alerts on a dead/hung daemon, a latched halt, a stuck (non-rebalancing) loop,
or a book that has drifted from the exchange. All exchange access goes through an
in-memory FakeBroker; the clock is injected so staleness is deterministic.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from execution.broker import PositionQuery, PositionStatus
from live.heartbeat import write_heartbeat
from live.tsmom_monitor import TsmomDaemonMonitor
from live.tsmom_state import TsmomBook, save_book

EX_SYMBOL = "BTC/USDT:USDT"
NOW = datetime(2026, 5, 30, 12, 0, tzinfo=timezone.utc)


class FakeBroker:
    def __init__(self, positions=None):
        self._positions = dict(positions or {})

    def get_position_state(self, symbol):
        pos = self._positions.get(symbol)
        if pos is None:
            return PositionQuery(PositionStatus.CLOSED)
        return PositionQuery(PositionStatus.OPEN, position=pos)


class UnknownBroker(FakeBroker):
    def get_position_state(self, symbol):
        return PositionQuery(PositionStatus.UNKNOWN, error="boom")


def _monitor(tmp_path, broker=None, **kw):
    kw.setdefault("heartbeat_path", tmp_path / "hb.json")
    kw.setdefault("state_path", tmp_path / "state.json")
    kw.setdefault("alert_log", tmp_path / "alerts.log")
    kw.setdefault("notify", lambda *a, **k: None)
    kw.setdefault("now_fn", lambda: NOW)
    return TsmomDaemonMonitor(broker=broker, **kw)


def _hb(epoch, **extra):
    hb = {"ts": "2026-05-30T12:00:00+00:00", "epoch": epoch}
    hb.update(extra)
    return hb


# ── alive (heartbeat freshness) ─────────────────────────────────────────────


def test_alive_fail_when_no_heartbeat(tmp_path):
    m = _monitor(tmp_path)
    c = m.check_alive(None, NOW.timestamp())
    assert not c.ok and "never" in c.detail


def test_alive_ok_when_fresh(tmp_path):
    m = _monitor(tmp_path)
    c = m.check_alive(_hb(NOW.timestamp() - 50), NOW.timestamp())
    assert c.ok


def test_alive_fail_when_stale(tmp_path):
    m = _monitor(tmp_path, max_heartbeat_age=300)
    c = m.check_alive(_hb(NOW.timestamp() - 600), NOW.timestamp())
    assert not c.ok and "dead or hung" in c.detail


def test_alive_fail_without_timestamp(tmp_path):
    m = _monitor(tmp_path)
    c = m.check_alive({"strategy": "tsmom"}, NOW.timestamp())
    assert not c.ok


# ── halt latch ──────────────────────────────────────────────────────────────


def test_halted_flag_alerts(tmp_path):
    m = _monitor(tmp_path)
    c = m.check_not_halted(_hb(NOW.timestamp(), halted=True))
    assert not c.ok and "HALTED" in c.detail


def test_not_halted_ok(tmp_path):
    m = _monitor(tmp_path)
    assert m.check_not_halted(_hb(NOW.timestamp(), halted=False)).ok


# ── rebalance freshness ──────────────────────────────────────────────────────


def test_rebalance_none_is_ok(tmp_path):
    m = _monitor(tmp_path)
    assert m.check_rebalance_fresh(_hb(NOW.timestamp()), NOW).ok


def test_rebalance_recent_ok(tmp_path):
    m = _monitor(tmp_path, max_rebalance_age_days=2)
    c = m.check_rebalance_fresh(_hb(NOW.timestamp(), last_rebalance="2026-05-29"), NOW)
    assert c.ok


def test_rebalance_stale_alerts(tmp_path):
    m = _monitor(tmp_path, max_rebalance_age_days=2)
    c = m.check_rebalance_fresh(_hb(NOW.timestamp(), last_rebalance="2026-05-20"), NOW)
    assert not c.ok and "stuck" in c.detail


def test_rebalance_unparseable_alerts(tmp_path):
    m = _monitor(tmp_path)
    c = m.check_rebalance_fresh(_hb(NOW.timestamp(), last_rebalance="garbage"), NOW)
    assert not c.ok


# ── book vs exchange reconcile ───────────────────────────────────────────────


def test_book_matches_ok(tmp_path):
    save_book(TsmomBook(positions={EX_SYMBOL: 2.0}), tmp_path / "state.json")
    broker = FakeBroker({EX_SYMBOL: {"contracts": 2.0, "side": "long"}})
    assert _monitor(tmp_path, broker=broker).check_book_matches().ok


def test_book_mismatch_detected(tmp_path):
    save_book(TsmomBook(positions={EX_SYMBOL: 2.0}), tmp_path / "state.json")
    broker = FakeBroker({EX_SYMBOL: {"contracts": 5.0, "side": "long"}})
    c = _monitor(tmp_path, broker=broker).check_book_matches()
    assert not c.ok and "vs exchange" in c.detail


def test_book_short_side_signed(tmp_path):
    save_book(TsmomBook(positions={EX_SYMBOL: -3.0}), tmp_path / "state.json")
    broker = FakeBroker({EX_SYMBOL: {"contracts": 3.0, "side": "short"}})
    assert _monitor(tmp_path, broker=broker).check_book_matches().ok


def test_book_empty_skips(tmp_path):
    save_book(TsmomBook(positions={}), tmp_path / "state.json")
    assert _monitor(tmp_path, broker=FakeBroker()).check_book_matches().ok


def test_book_no_broker_skips(tmp_path):
    save_book(TsmomBook(positions={EX_SYMBOL: 2.0}), tmp_path / "state.json")
    c = _monitor(tmp_path, broker=None).check_book_matches()
    assert c.ok and "skipped" in c.detail


def test_book_unknown_state_flags(tmp_path):
    save_book(TsmomBook(positions={EX_SYMBOL: 2.0}), tmp_path / "state.json")
    c = _monitor(tmp_path, broker=UnknownBroker()).check_book_matches()
    assert not c.ok and "unavailable" in c.detail


# ── orchestration (run_once over real files) ─────────────────────────────────


def test_run_once_all_healthy(tmp_path):
    write_heartbeat(
        {"strategy": "tsmom", "halted": False, "last_rebalance": "2026-05-30"},
        tmp_path / "hb.json",
    )
    save_book(TsmomBook(positions={EX_SYMBOL: 2.0}), tmp_path / "state.json")
    broker = FakeBroker({EX_SYMBOL: {"contracts": 2.0, "side": "long"}})
    # now_fn defaults to NOW, but write_heartbeat stamps the real clock — use the
    # real clock here so the freshly-written beat is fresh.
    m = _monitor(tmp_path, broker=broker, now_fn=lambda: datetime.now(timezone.utc))
    assert m.run_once() is True
    assert not (tmp_path / "alerts.log").exists()


def test_run_once_dead_daemon_alerts(tmp_path):
    # No heartbeat file at all → daemon_alive fails → run_once False + alert logged.
    save_book(TsmomBook(positions={}), tmp_path / "state.json")
    m = _monitor(tmp_path, broker=FakeBroker())
    assert m.run_once() is False
    assert (tmp_path / "alerts.log").read_text().strip()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
