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
        monkeypatch.setattr(
            mon_mod, "load_state", lambda: {"BTC/USDT:USDT": _pos("BTC/USDT:USDT", "long", 1.0)}
        )
        broker = MockBroker(positions={"BTC/USDT:USDT": {"side": "long", "contracts": 1.0}})
        mon = HealthMonitor(broker=broker, symbols=["BTC/USDT:USDT"])
        assert mon.check_positions_match().ok

    def test_orphan_detected(self, monkeypatch):
        monkeypatch.setattr(mon_mod, "load_state", lambda: {})
        broker = MockBroker(positions={"BTC/USDT:USDT": {"side": "long", "contracts": 1.0}})
        mon = HealthMonitor(broker=broker, symbols=["BTC/USDT:USDT"])
        c = mon.check_positions_match()
        assert not c.ok and "orphan" in c.detail

    def test_stale_local_detected(self, monkeypatch):
        monkeypatch.setattr(mon_mod, "load_state", lambda: {"BTC/USDT:USDT": _pos("BTC/USDT:USDT")})
        broker = MockBroker(positions={})
        mon = HealthMonitor(broker=broker, symbols=["BTC/USDT:USDT"])
        c = mon.check_positions_match()
        assert not c.ok and "exchange flat" in c.detail

    def test_size_diff_detected(self, monkeypatch):
        monkeypatch.setattr(
            mon_mod, "load_state", lambda: {"BTC/USDT:USDT": _pos("BTC/USDT:USDT", "long", 1.0)}
        )
        broker = MockBroker(positions={"BTC/USDT:USDT": {"side": "long", "contracts": 2.0}})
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
        mon = HealthMonitor(
            broker=MockBroker(positions={}),
            symbols=["BTC/USDT:USDT"],
            max_heartbeat_age=300,
            alert_log=tmp_path / "a.log",
            notify=None,
        )
        assert mon.run_once() is True
        assert not (tmp_path / "a.log").exists()  # no alert written

    def test_run_once_alerts_to_file_on_failure(self, hb_path, tmp_path):
        # no heartbeat written → loop_running fails
        alert_log = tmp_path / "a.log"
        sent = []
        mon = HealthMonitor(
            broker=None, alert_log=alert_log, notify=lambda m, level="info": sent.append((level, m))
        )
        assert mon.run_once() is False
        assert alert_log.exists()
        contents = alert_log.read_text()
        assert "loop_running" in contents
        assert sent and sent[0][0] == "critical"


class TestAdditionalChecks:
    def test_heartbeat_without_timestamp_fails(self, hb_path):
        # A heartbeat file present but missing its timestamp can't prove liveness.
        hb_path.write_text('{"equity": 1}', encoding="utf-8")
        mon = HealthMonitor(broker=None)
        c = mon.check_loop_running()
        assert not c.ok and "no timestamp" in c.detail

    def test_side_diff_detected(self, monkeypatch):
        monkeypatch.setattr(
            mon_mod, "load_state", lambda: {"BTC/USDT:USDT": _pos("BTC/USDT:USDT", "long", 1.0)}
        )
        broker = MockBroker(positions={"BTC/USDT:USDT": {"side": "short", "contracts": 1.0}})
        mon = HealthMonitor(broker=broker, symbols=["BTC/USDT:USDT"])
        c = mon.check_positions_match()
        assert not c.ok and "side differs" in c.detail


class TestRunLoop:
    def test_run_loops_until_keyboard_interrupt(self, hb_path, tmp_path, monkeypatch):
        write_heartbeat({}, path=hb_path)
        monkeypatch.setattr(mon_mod, "load_state", lambda: {})
        calls = {"n": 0}

        def fake_sleep(_s):
            calls["n"] += 1
            raise KeyboardInterrupt

        monkeypatch.setattr(mon_mod.time, "sleep", fake_sleep)
        mon = HealthMonitor(
            broker=MockBroker(positions={}),
            symbols=["BTC/USDT:USDT"],
            max_heartbeat_age=300,
            alert_log=tmp_path / "a.log",
            notify=None,
        )
        mon.run(interval=1)  # KeyboardInterrupt is caught internally → returns
        assert calls["n"] == 1


class TestBuildBrokerAndCli:
    def test_build_broker_constructs_with_testnet_flag(self, monkeypatch):
        import execution.broker as eb

        captured: dict = {}

        class FakeBroker:
            def __init__(self, testnet=True):
                captured["testnet"] = testnet

        monkeypatch.setattr(eb, "Broker", FakeBroker)
        b = mon_mod._build_broker(testnet=True)
        assert isinstance(b, FakeBroker) and captured["testnet"] is True

    def test_main_once_no_broker_healthy(self, hb_path):
        write_heartbeat({}, path=hb_path)
        assert mon_mod.main(["--once", "--no-broker", "--max-age", "300"]) == 0

    def test_main_once_unhealthy_returns_one(self, hb_path, tmp_path, monkeypatch):
        # No heartbeat → loop_running fails → rc 1. Redirect the alert log to tmp.
        monkeypatch.setattr(mon_mod, "ALERT_LOG", tmp_path / "a.log")
        assert mon_mod.main(["--once", "--no-broker", "--max-age", "60"]) == 1

    def test_main_builds_broker_for_check(self, hb_path, monkeypatch):
        write_heartbeat({}, path=hb_path)
        monkeypatch.setattr(mon_mod, "load_state", lambda: {})
        monkeypatch.setattr(mon_mod, "_build_broker", lambda testnet: MockBroker(positions={}))
        assert mon_mod.main(["--once", "--mainnet", "--max-age", "300"]) == 0

    def test_main_broker_build_failure_falls_back(self, hb_path, monkeypatch):
        write_heartbeat({}, path=hb_path)

        def boom(testnet):
            raise RuntimeError("no network")

        monkeypatch.setattr(mon_mod, "_build_broker", boom)
        # Falls back to heartbeat-only; fresh beat → healthy → rc 0.
        assert mon_mod.main(["--once", "--max-age", "300"]) == 0

    def test_main_run_loop_path(self, hb_path, monkeypatch):
        write_heartbeat({}, path=hb_path)
        monkeypatch.setattr(
            mon_mod.time, "sleep", lambda _s: (_ for _ in ()).throw(KeyboardInterrupt)
        )
        assert mon_mod.main(["--interval", "1", "--no-broker"]) == 0


# --------------------------------------------------------------------------- #
# UNKNOWN exchange state (API error) must read as "unreadable", not "flat".
# Regression: get_position collapses an API error to None (cf PR #175/#250).
# --------------------------------------------------------------------------- #
from execution.broker import PositionQuery, PositionStatus  # noqa: E402


class _StateBroker:
    def __init__(self, states):
        self.states = states

    def get_position_state(self, sym):
        return self.states.get(sym, PositionQuery(PositionStatus.CLOSED))

    def get_position(self, sym):  # pragma: no cover - must not be used
        raise AssertionError("get_position must not be used when get_position_state exists")


def test_unknown_state_reported_not_flat(monkeypatch):
    monkeypatch.setattr(mon_mod, "load_state", lambda: {"BTC/USDT:USDT": _pos("BTC/USDT:USDT")})
    broker = _StateBroker({"BTC/USDT:USDT": PositionQuery(PositionStatus.UNKNOWN, error="boom")})
    mon = HealthMonitor(broker=broker, symbols=["BTC/USDT:USDT"])
    c = mon.check_positions_match()
    assert not c.ok
    assert "unreadable" in c.detail and "exchange flat" not in c.detail


def test_open_state_still_matches(monkeypatch):
    monkeypatch.setattr(
        mon_mod, "load_state", lambda: {"BTC/USDT:USDT": _pos("BTC/USDT:USDT", "long", 1.0)}
    )
    broker = _StateBroker(
        {
            "BTC/USDT:USDT": PositionQuery(
                PositionStatus.OPEN, position={"side": "long", "contracts": 1.0}
            )
        }
    )
    mon = HealthMonitor(broker=broker, symbols=["BTC/USDT:USDT"])
    assert mon.check_positions_match().ok
