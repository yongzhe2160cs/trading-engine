"""Tests for live/monitor.py — health checks + alerting."""
import pytest

import live.heartbeat as hb_mod
import live.monitor as mon_mod
from live.heartbeat import write_heartbeat
from live.monitor import HealthMonitor
from risk.manager import Position


class MockBroker:
    def __init__(self, positions=None, raise_on=None):
        self.positions = positions or {}
        self.raise_on = raise_on

    def get_position(self, sym):
        if self.raise_on == sym:
            raise RuntimeError("boom")
        return self.positions.get(sym)


def _pos(symbol, side="long", size=1.0):
    return Position(symbol=symbol, side=side, entry=100.0, sl=98.0, tp=106.0, size=size)


@pytest.fixture
def hb_path(tmp_path, monkeypatch):
    p = tmp_path / "hb.json"
    monkeypatch.setattr(hb_mod, "HEARTBEAT_FILE", p)
    return p


class TestLoopRunning:
    def test_no_heartbeat_fails(self, hb_path):
        mon = HealthMonitor(broker=None)
        c = mon.check_loop_running()
        assert not c.ok and "no heartbeat" in c.detail

    def test_fresh_heartbeat_ok(self, hb_path):
        write_heartbeat({"equity": 10_000}, path=hb_path)
        mon = HealthMonitor(broker=None, max_heartbeat_age=300)
        c = mon.check_loop_running()
        assert c.ok

    def test_stale_heartbeat_fails(self, hb_path):
        write_heartbeat({}, path=hb_path)
        hb = hb_mod.read_heartbeat(hb_path)
        mon = HealthMonitor(broker=None, max_heartbeat_age=60)
        c = mon.check_loop_running(now_epoch=hb["epoch"] + 600)
        assert not c.ok and "stalled or dead" in c.detail


class TestPositionsMatch:
    def test_skipped_without_broker(self):
        mon = HealthMonitor(broker=None)
        c = mon.check_positions_match()
        assert c.ok and "skipped" in c.detail

    def test_match_ok(self, monkeypatch):
        monkeypatch.setattr(mon_mod, "load_state",
                            lambda: {"BTC/USDT:USDT": _pos("BTC/USDT:USDT", "long", 1.0)})
        broker = MockBroker(positions={"BTC/USDT:USDT":
                                       {"side": "long", "contracts": 1.0}})
        mon = HealthMonitor(broker=broker, symbols=["BTC/USDT:USDT"])
        assert mon.check_positions_match().ok

    def test_orphan_detected(self, monkeypatch):
        monkeypatch.setattr(mon_mod, "load_state", lambda: {})
        broker = MockBroker(positions={"BTC/USDT:USDT":
                                       {"side": "long", "contracts": 1.0}})
        mon = HealthMonitor(broker=broker, symbols=["BTC/USDT:USDT"])
        c = mon.check_positions_match()
        assert not c.ok and "orphan" in c.detail

    def test_stale_local_detected(self, monkeypatch):
        monkeypatch.setattr(mon_mod, "load_state",
                            lambda: {"BTC/USDT:USDT": _pos("BTC/USDT:USDT")})
        broker = MockBroker(positions={})
        mon = HealthMonitor(broker=broker, symbols=["BTC/USDT:USDT"])
        c = mon.check_positions_match()
        assert not c.ok and "exchange flat" in c.detail

    def test_size_diff_detected(self, monkeypatch):
        monkeypatch.setattr(mon_mod, "load_state",
                            lambda: {"BTC/USDT:USDT": _pos("BTC/USDT:USDT", "long", 1.0)})
        broker = MockBroker(positions={"BTC/USDT:USDT":
                                       {"side": "long", "contracts": 2.0}})
        mon = HealthMonitor(broker=broker, symbols=["BTC/USDT:USDT"])
        c = mon.check_positions_match()
        assert not c.ok and "size differs" in c.detail

    def test_query_error_reported(self, monkeypatch):
        monkeypatch.setattr(mon_mod, "load_state", lambda: {})
        broker = MockBroker(raise_on="BTC/USDT:USDT")
        mon = HealthMonitor(broker=broker, symbols=["BTC/USDT:USDT"])
        c = mon.check_positions_match()
        assert not c.ok and "query failed" in c.detail


class TestRunOnceAndAlert:
    def test_run_once_healthy(self, hb_path, tmp_path, monkeypatch):
        write_heartbeat({}, path=hb_path)
        monkeypatch.setattr(mon_mod, "load_state", lambda: {})
        mon = HealthMonitor(broker=MockBroker(positions={}), symbols=["BTC/USDT:USDT"],
                            max_heartbeat_age=300, alert_log=tmp_path / "a.log",
                            notify=None)
        assert mon.run_once() is True
        assert not (tmp_path / "a.log").exists()   # no alert written

    def test_run_once_alerts_to_file_on_failure(self, hb_path, tmp_path):
        # no heartbeat written → loop_running fails
        alert_log = tmp_path / "a.log"
        sent = []
        mon = HealthMonitor(broker=None, alert_log=alert_log,
                            notify=lambda m, level="info": sent.append((level, m)))
        assert mon.run_once() is False
        assert alert_log.exists()
        contents = alert_log.read_text()
        assert "loop_running" in contents
        assert sent and sent[0][0] == "critical"
