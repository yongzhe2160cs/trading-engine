"""Tests for live/heartbeat.py — liveness stamp round-trip + age math."""

import json

import pytest

from live.heartbeat import (
    write_heartbeat,
    read_heartbeat,
    heartbeat_age_seconds,
    clear_heartbeat,
)


def test_write_then_read_round_trip(tmp_path):
    p = tmp_path / "hb.json"
    write_heartbeat({"equity": 10_000.0, "open_positions": 2, "mode": "live"}, path=p)
    hb = read_heartbeat(p)
    assert hb is not None
    assert hb["equity"] == 10_000.0
    assert hb["open_positions"] == 2
    assert hb["mode"] == "live"
    assert "ts" in hb and "epoch" in hb and "pid" in hb


def test_read_missing_file_returns_none(tmp_path):
    assert read_heartbeat(tmp_path / "nope.json") is None


def test_read_corrupt_file_returns_none(tmp_path):
    p = tmp_path / "hb.json"
    p.write_text("not json {{{", encoding="utf-8")
    assert read_heartbeat(p) is None


def test_age_uses_injected_now_epoch(tmp_path):
    p = tmp_path / "hb.json"
    write_heartbeat({}, path=p)
    hb = read_heartbeat(p)
    age = heartbeat_age_seconds(hb, now_epoch=hb["epoch"] + 120.0)
    assert age == pytest.approx(120.0, abs=0.01)


def test_age_none_when_no_timestamp():
    assert heartbeat_age_seconds(None) is None
    assert heartbeat_age_seconds({"foo": 1}) is None


def test_age_falls_back_to_iso_when_no_epoch():
    hb = {"ts": "2026-05-30T00:00:00+00:00"}
    age = heartbeat_age_seconds(
        hb,
        now_epoch=__import__("datetime")
        .datetime.fromisoformat("2026-05-30T00:01:00+00:00")
        .timestamp(),
    )
    assert age == pytest.approx(60.0, abs=0.01)


def test_age_none_when_iso_timestamp_is_malformed():
    # A non-ISO `ts` (and no epoch) can't be parsed → None, not a crash.
    assert heartbeat_age_seconds({"ts": "not-a-timestamp"}) is None


def test_clear_removes_file(tmp_path):
    p = tmp_path / "hb.json"
    write_heartbeat({}, path=p)
    assert p.exists()
    clear_heartbeat(p)
    assert not p.exists()


def test_atomic_write_leaves_valid_json(tmp_path):
    p = tmp_path / "hb.json"
    write_heartbeat({"x": 1}, path=p)
    json.loads(p.read_text())  # must not raise
    assert not p.with_suffix(".tmp").exists()
