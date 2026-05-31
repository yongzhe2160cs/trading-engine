"""Chaos tests for live/health.py — the host-health checker.

Inject host-level failures (full disk, unwritable dirs, corrupt state file, a
broker that raises or returns garbage, a skewed clock) and assert each surfaces
as a failed HealthResult and that ``assert_healthy`` refuses to start on a
*critical* failure.
"""

import json
import shutil

import pytest

import live.health as health_mod
from live.health import HealthChecker, HealthCheckError, HealthResult


def _r(results, name):
    return next(r for r in results if r.name == name)


# ── Broker doubles ────────────────────────────────────────────────────────────


class GoodBroker:
    def __init__(self, equity=10_000.0, server_ms=None):
        self._equity = equity
        self._server_ms = server_ms

    def get_equity(self):
        return self._equity

    def server_time_ms(self):
        return self._server_ms


class FlakyEquityBroker:
    """Raises on the first ``fail_times`` equity calls, then succeeds."""

    def __init__(self, fail_times=2, equity=5_000.0):
        self.calls = 0
        self.fail_times = fail_times
        self._equity = equity

    def get_equity(self):
        self.calls += 1
        if self.calls <= self.fail_times:
            raise ConnectionError("exchange timeout")
        return self._equity


class DeadBroker:
    def get_equity(self):
        raise ConnectionError("exchange unreachable")

    def server_time_ms(self):
        raise ConnectionError("exchange unreachable")


# ── fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture
def tmp_dirs(tmp_path):
    data = tmp_path / "data"
    logs = tmp_path / "logs"
    data.mkdir()
    logs.mkdir()
    return data, logs


def _checker(tmp_dirs, broker=None, **kw):
    data, logs = tmp_dirs
    kw.setdefault("state_file", data / "live_state.json")
    return HealthChecker(broker=broker, data_dir=data, log_dir=logs, **kw)


# ── disk space ────────────────────────────────────────────────────────────────


def test_disk_space_ok(tmp_dirs):
    res = _checker(tmp_dirs).check_disk_space()
    assert res.ok


def test_disk_space_fails_when_low(tmp_dirs, monkeypatch):
    Usage = shutil.disk_usage(".").__class__

    def fake_usage(_):
        return Usage(total=100 * 1024**2, used=99 * 1024**2, free=1 * 1024**2)  # 1 MB free

    monkeypatch.setattr(health_mod.shutil, "disk_usage", fake_usage)
    res = _checker(tmp_dirs, min_free_mb=200.0).check_disk_space()
    assert not res.ok
    assert res.critical


def test_disk_space_handles_stat_error(tmp_dirs, monkeypatch):
    def boom(_):
        raise OSError("stat failed")

    monkeypatch.setattr(health_mod.shutil, "disk_usage", boom)
    res = _checker(tmp_dirs).check_disk_space()
    assert not res.ok


# ── dir writability ───────────────────────────────────────────────────────────


def test_dirs_writable_ok(tmp_dirs):
    assert _checker(tmp_dirs).check_dirs_writable().ok


def test_dirs_writable_fails_on_write_error(tmp_dirs, monkeypatch):
    def boom(self, *a, **k):
        raise PermissionError("read-only filesystem")

    monkeypatch.setattr(health_mod.Path, "write_text", boom)
    res = _checker(tmp_dirs).check_dirs_writable()
    assert not res.ok
    assert res.critical


# ── state integrity ───────────────────────────────────────────────────────────


def test_state_integrity_no_file(tmp_dirs):
    assert _checker(tmp_dirs).check_state_integrity().ok


def test_state_integrity_valid_json(tmp_dirs):
    data, _ = tmp_dirs
    sf = data / "live_state.json"
    sf.write_text(json.dumps({"positions": {"BTC/USDT:USDT": {}}}))
    res = _checker(tmp_dirs, state_file=sf).check_state_integrity()
    assert res.ok
    assert "1 position" in res.detail


def test_state_integrity_corrupt_json_is_noncritical_failure(tmp_dirs):
    data, _ = tmp_dirs
    sf = data / "live_state.json"
    sf.write_text("{not valid json ::::")
    res = _checker(tmp_dirs, state_file=sf).check_state_integrity()
    assert not res.ok
    assert not res.critical  # loader starts fresh; loud but not fatal


def test_state_integrity_non_object(tmp_dirs):
    data, _ = tmp_dirs
    sf = data / "live_state.json"
    sf.write_text("[1, 2, 3]")
    res = _checker(tmp_dirs, state_file=sf).check_state_integrity()
    assert not res.ok


# ── clock drift ───────────────────────────────────────────────────────────────


def test_clock_drift_skipped_without_broker(tmp_dirs):
    res = _checker(tmp_dirs).check_clock_drift()
    assert res.ok
    assert not res.critical


def test_clock_drift_within_tolerance(tmp_dirs):
    broker = GoodBroker(server_ms=1_000_000)
    chk = _checker(tmp_dirs, broker=broker, now_fn=lambda: 1000.5)  # 0.5s drift
    assert chk.check_clock_drift().ok


def test_clock_drift_exceeds_tolerance(tmp_dirs):
    broker = GoodBroker(server_ms=1_000_000)  # = 1000.0s
    chk = _checker(tmp_dirs, broker=broker, now_fn=lambda: 1100.0, max_clock_drift_s=5.0)
    res = chk.check_clock_drift()
    assert not res.ok


def test_clock_drift_server_time_error(tmp_dirs):
    chk = _checker(tmp_dirs, broker=DeadBroker())
    res = chk.check_clock_drift()
    assert not res.ok
    assert not res.critical


def test_clock_drift_none_server_time(tmp_dirs):
    chk = _checker(tmp_dirs, broker=GoodBroker(server_ms=None))
    res = chk.check_clock_drift()
    assert not res.ok


# ── broker reachability ───────────────────────────────────────────────────────


def test_broker_reachable_skipped_without_broker(tmp_dirs):
    res = _checker(tmp_dirs).check_broker_reachable()
    assert res.ok
    assert not res.critical


def test_broker_reachable_ok(tmp_dirs):
    res = _checker(tmp_dirs, broker=GoodBroker(equity=7_500.0)).check_broker_reachable()
    assert res.ok
    assert "7500" in res.detail


def test_broker_reachable_recovers_via_retry(tmp_dirs, monkeypatch):
    # No real sleeping during the retry backoff.
    monkeypatch.setattr(health_mod.time, "sleep", lambda *_: None)
    broker = FlakyEquityBroker(fail_times=2, equity=4_000.0)
    res = _checker(tmp_dirs, broker=broker).check_broker_reachable()
    assert res.ok
    assert broker.calls == 3  # two failures then success


def test_broker_reachable_fails_when_down(tmp_dirs, monkeypatch):
    monkeypatch.setattr(health_mod.time, "sleep", lambda *_: None)
    res = _checker(tmp_dirs, broker=DeadBroker()).check_broker_reachable()
    assert not res.ok
    assert res.critical


def test_broker_reachable_rejects_garbage_equity(tmp_dirs):
    res = _checker(tmp_dirs, broker=GoodBroker(equity=float("nan"))).check_broker_reachable()
    assert not res.ok


def test_broker_reachable_rejects_negative_equity(tmp_dirs):
    res = _checker(tmp_dirs, broker=GoodBroker(equity=-100.0)).check_broker_reachable()
    assert not res.ok


# ── memory ────────────────────────────────────────────────────────────────────


def test_memory_ok(tmp_dirs, monkeypatch):
    monkeypatch.setattr(health_mod, "process_rss_mb", lambda: 100.0)
    res = _checker(tmp_dirs, max_rss_mb=2048.0).check_memory()
    assert res.ok
    assert not res.critical


def test_memory_over_ceiling_warns(tmp_dirs, monkeypatch):
    monkeypatch.setattr(health_mod, "process_rss_mb", lambda: 9_999.0)
    res = _checker(tmp_dirs, max_rss_mb=2048.0).check_memory()
    assert not res.ok
    assert not res.critical  # leak guard is warn-only


def test_memory_unavailable(tmp_dirs, monkeypatch):
    monkeypatch.setattr(health_mod, "process_rss_mb", lambda: None)
    assert _checker(tmp_dirs).check_memory().ok


# ── heartbeat ─────────────────────────────────────────────────────────────────


def test_heartbeat_none_is_ok_on_cold_start(tmp_dirs, monkeypatch):
    monkeypatch.setattr(health_mod, "read_heartbeat", lambda: None)
    res = _checker(tmp_dirs).check_heartbeat()
    assert res.ok
    assert not res.critical


def test_heartbeat_fresh(tmp_dirs, monkeypatch):
    monkeypatch.setattr(health_mod, "read_heartbeat", lambda: {"epoch": 1000.0})
    chk = _checker(tmp_dirs, now_fn=lambda: 1010.0, max_heartbeat_age_s=300)
    assert chk.check_heartbeat().ok


def test_heartbeat_stale_fails(tmp_dirs, monkeypatch):
    monkeypatch.setattr(health_mod, "read_heartbeat", lambda: {"epoch": 1000.0})
    chk = _checker(tmp_dirs, now_fn=lambda: 5000.0, max_heartbeat_age_s=300)
    assert not chk.check_heartbeat().ok


# ── orchestration: run / assert_healthy ───────────────────────────────────────


def test_run_returns_all_checks(tmp_dirs):
    results = _checker(tmp_dirs, broker=GoodBroker(server_ms=None)).run()
    names = {r.name for r in results}
    assert names == {
        "disk_space",
        "dirs_writable",
        "state_integrity",
        "clock_drift",
        "broker_reachable",
        "memory",
        "heartbeat",
    }


def test_assert_healthy_passes_clean(tmp_dirs, monkeypatch):
    monkeypatch.setattr(health_mod, "process_rss_mb", lambda: 50.0)
    chk = _checker(tmp_dirs, broker=GoodBroker(equity=8_000.0, server_ms=None))
    results = chk.assert_healthy()
    assert all(r.ok or not r.critical for r in results)


def test_assert_healthy_raises_on_critical_failure(tmp_dirs, monkeypatch):
    # Force a critical disk failure.
    Usage = shutil.disk_usage(".").__class__
    monkeypatch.setattr(
        health_mod.shutil,
        "disk_usage",
        lambda _: Usage(total=100 * 1024**2, used=100 * 1024**2, free=0),
    )
    chk = _checker(tmp_dirs, broker=GoodBroker(server_ms=None), min_free_mb=200.0)
    with pytest.raises(HealthCheckError, match="disk_space"):
        chk.assert_healthy()


def test_assert_healthy_tolerates_noncritical_failures(tmp_dirs, monkeypatch):
    # A corrupt state file is non-critical — assert_healthy must NOT raise.
    data, _ = tmp_dirs
    sf = data / "live_state.json"
    sf.write_text("garbage{{{")
    monkeypatch.setattr(health_mod, "process_rss_mb", lambda: 50.0)
    chk = HealthChecker(
        broker=GoodBroker(server_ms=None),
        data_dir=data,
        log_dir=tmp_dirs[1],
        state_file=sf,
    )
    results = chk.assert_healthy()  # should not raise
    assert not _r(results, "state_integrity").ok


def test_healthresult_str_formatting():
    assert str(HealthResult("x", True, "fine")).startswith("[OK  ]")
    assert str(HealthResult("x", False, "bad")).startswith("[FAIL]")
    assert str(HealthResult("x", False, "meh", critical=False)).startswith("[WARN]")
