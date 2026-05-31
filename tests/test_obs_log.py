"""Tests for the structured event log (utils.obs_log) and GET /api/logs.

The event store is a JSONL file whose path is taken from ``OBS_LOG_FILE`` on
every call, so every test points it at a unique tmp file via monkeypatch —
nothing touches the real ``logs/events.jsonl``.
"""

import importlib
import json
from datetime import datetime, timezone

import pytest


@pytest.fixture
def obs(tmp_path, monkeypatch):
    """Fresh obs_log module bound to a tmp event file."""
    log_file = tmp_path / "events.jsonl"
    monkeypatch.setenv("OBS_LOG_FILE", str(log_file))
    import utils.obs_log as obs_log

    importlib.reload(obs_log)
    return obs_log


def _fixed_clock(ts="2026-05-31T12:00:00+00:00"):
    dt = datetime.fromisoformat(ts)
    return lambda: dt


def test_log_event_writes_one_json_line(obs):
    rec = obs.log_event("tsmom_daemon", "rebalance_start", equity=10000.0, clock=_fixed_clock())
    path = obs.event_log_path()
    lines = path.read_text().splitlines()
    assert len(lines) == 1
    parsed = json.loads(lines[0])
    assert parsed["component"] == "tsmom_daemon"
    assert parsed["event"] == "rebalance_start"
    assert parsed["level"] == "info"
    assert parsed["equity"] == 10000.0
    assert parsed["ts"] == "2026-05-31T12:00:00+00:00"
    # Returned dict mirrors what was written.
    assert rec["event"] == parsed["event"]


def test_read_events_newest_first(obs):
    obs.log_event("tsmom_daemon", "first")
    obs.log_event("tsmom_daemon", "second")
    obs.log_event("tsmom_daemon", "third")
    events = obs.read_events(limit=10)
    assert [e["event"] for e in events] == ["third", "second", "first"]


def test_read_events_respects_limit(obs):
    for i in range(5):
        obs.log_event("c", f"e{i}")
    assert len(obs.read_events(limit=2)) == 2


def test_read_events_filters(obs):
    obs.log_event("tsmom_daemon", "rebalance_executed", level="info")
    obs.log_event("tsmom_daemon", "flatten", level="critical")
    obs.log_event("api", "settings_saved", level="info")

    assert {e["component"] for e in obs.read_events(component="api")} == {"api"}
    assert {e["event"] for e in obs.read_events(level="critical")} == {"flatten"}
    assert {e["event"] for e in obs.read_events(event="flatten")} == {"flatten"}


def test_read_events_empty_when_no_file(obs):
    assert obs.read_events() == []


def test_unknown_level_falls_back_to_info(obs):
    rec = obs.log_event("c", "e", level="bogus")
    assert rec["level"] == "info"


def test_reserved_keys_not_clobbered_by_fields(obs):
    # ts/epoch are merged from **fields only if absent — a caller field of the
    # same name must not overwrite the stamped values.
    rec = obs.log_event("c", "real_event", ts="hacked", epoch="hacked", clock=_fixed_clock())
    assert rec["ts"] == "2026-05-31T12:00:00+00:00"
    assert rec["epoch"] != "hacked"


def test_malformed_lines_are_skipped(obs):
    obs.log_event("c", "good")
    with obs.event_log_path().open("a") as fh:
        fh.write("not json at all\n")
        fh.write("\n")
    events = obs.read_events()
    assert [e["event"] for e in events] == ["good"]


def test_non_serialisable_field_coerced_via_str(obs):
    class Weird:
        def __str__(self):
            return "weird-obj"

    rec = obs.log_event("c", "e", obj=Weird())
    line = obs.event_log_path().read_text().splitlines()[0]
    assert "weird-obj" in line
    assert json.loads(line)["obj"] == "weird-obj"


def test_trim_keeps_recent_half(obs, monkeypatch):
    monkeypatch.setenv("OBS_LOG_MAX_LINES", "100")
    for i in range(150):
        obs.log_event("c", f"e{i}")
    lines = obs.event_log_path().read_text().splitlines()
    # Trimmed to at most max_lines; keeps the newest events.
    assert len(lines) <= 100
    events = obs.read_events(limit=1)
    assert events[0]["event"] == "e149"


# ── API endpoint ───────────────────────────────────────────────────────────────

fastapi = pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402


def test_api_logs_endpoint(tmp_path, monkeypatch):
    log_file = tmp_path / "events.jsonl"
    monkeypatch.setenv("OBS_LOG_FILE", str(log_file))
    import utils.obs_log as obs_log

    importlib.reload(obs_log)
    obs_log.log_event("tsmom_daemon", "rebalance_executed", n_orders=3)
    obs_log.log_event("tsmom_daemon", "flatten", level="critical", reason="breaker")

    import app as appmod

    client = TestClient(appmod.app)

    r = client.get("/api/logs")
    assert r.status_code == 200
    body = r.json()
    assert body["count"] == 2
    assert body["events"][0]["event"] == "flatten"  # newest first

    r2 = client.get("/api/logs", params={"level": "critical"})
    assert r2.json()["count"] == 1
    assert r2.json()["events"][0]["reason"] == "breaker"

    r3 = client.get("/api/logs", params={"limit": 1})
    assert r3.json()["count"] == 1
