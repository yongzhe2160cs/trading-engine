"""
Tests for live/state.py — position persistence round-trips.
"""

import json
from datetime import datetime, timezone

import pytest

from live.state import save_state, load_state, load_snapshot, clear_state
from risk.manager import RiskManager, Position


def _make_rm_with_positions():
    rm = RiskManager(equity=12_000)
    rm.open_positions["BTC/USDT:USDT"] = Position(
        symbol="BTC/USDT:USDT",
        side="long",
        entry=95_000.0,
        sl=93_000.0,
        tp=98_500.0,
        size=0.05,
        entry_time=datetime(2026, 5, 29, 10, 0, 0, tzinfo=timezone.utc),
        sl_dist=2_000.0,
        best_price=96_500.0,
        be_triggered=True,
    )
    rm.open_positions["ETH/USDT:USDT"] = Position(
        symbol="ETH/USDT:USDT",
        side="short",
        entry=3_500.0,
        sl=3_600.0,
        tp=3_200.0,
        size=1.2,
        sl_dist=100.0,
        best_price=3_450.0,
        be_triggered=False,
    )
    return rm


class TestSaveLoadRoundTrip:
    def test_load_empty_when_no_file(self, tmp_path):
        result = load_state(tmp_path / "nonexistent.json")
        assert result == {}

    def test_round_trip_position_count(self, tmp_path):
        rm = _make_rm_with_positions()
        path = tmp_path / "state.json"
        save_state.__wrapped__ = None  # ensure no monkeypatching
        # Call with path override by temporarily patching STATE_FILE
        import live.state as state_mod

        orig = state_mod.STATE_FILE
        state_mod.STATE_FILE = path
        try:
            save_state(rm)
            loaded = load_state(path)
        finally:
            state_mod.STATE_FILE = orig

        assert len(loaded) == 2

    def test_round_trip_field_values(self, tmp_path):
        rm = _make_rm_with_positions()
        import live.state as state_mod

        path = tmp_path / "state.json"
        orig = state_mod.STATE_FILE
        state_mod.STATE_FILE = path
        try:
            save_state(rm)
            loaded = load_state(path)
        finally:
            state_mod.STATE_FILE = orig

        btc = loaded["BTC/USDT:USDT"]
        assert btc.symbol == "BTC/USDT:USDT"
        assert btc.side == "long"
        assert btc.entry == pytest.approx(95_000.0)
        assert btc.sl == pytest.approx(93_000.0)
        assert btc.size == pytest.approx(0.05)
        assert btc.be_triggered is True
        assert btc.best_price == pytest.approx(96_500.0)
        assert btc.sl_dist == pytest.approx(2_000.0)

    def test_entry_time_round_trips_as_datetime(self, tmp_path):
        rm = _make_rm_with_positions()
        import live.state as state_mod

        path = tmp_path / "state.json"
        orig = state_mod.STATE_FILE
        state_mod.STATE_FILE = path
        try:
            save_state(rm)
            loaded = load_state(path)
        finally:
            state_mod.STATE_FILE = orig

        btc = loaded["BTC/USDT:USDT"]
        assert isinstance(btc.entry_time, datetime)
        assert btc.entry_time.tzinfo is not None

    def test_file_is_valid_json(self, tmp_path):
        rm = _make_rm_with_positions()
        import live.state as state_mod

        path = tmp_path / "state.json"
        orig = state_mod.STATE_FILE
        state_mod.STATE_FILE = path
        try:
            save_state(rm)
        finally:
            state_mod.STATE_FILE = orig

        # Should not raise
        data = json.loads(path.read_text())
        assert "positions" in data
        assert "equity" in data
        assert "saved_at" in data

    def test_clear_state_removes_file(self, tmp_path):
        rm = _make_rm_with_positions()
        import live.state as state_mod

        path = tmp_path / "state.json"
        orig = state_mod.STATE_FILE
        state_mod.STATE_FILE = path
        try:
            save_state(rm)
            assert path.exists()
            clear_state()
            assert not path.exists()
        finally:
            state_mod.STATE_FILE = orig

    def test_save_overwrites_previous(self, tmp_path):
        """Second save with fewer positions should correctly overwrite."""
        rm = _make_rm_with_positions()
        import live.state as state_mod

        path = tmp_path / "state.json"
        orig = state_mod.STATE_FILE
        state_mod.STATE_FILE = path
        try:
            save_state(rm)
            # Close one position
            del rm.open_positions["ETH/USDT:USDT"]
            save_state(rm)
            loaded = load_state(path)
        finally:
            state_mod.STATE_FILE = orig

        assert len(loaded) == 1
        assert "BTC/USDT:USDT" in loaded
        assert "ETH/USDT:USDT" not in loaded

    def test_load_gracefully_handles_corrupt_file(self, tmp_path):
        path = tmp_path / "state.json"
        path.write_text("this is not valid json {{{", encoding="utf-8")
        result = load_state(path)
        assert result == {}  # no positions restored from a corrupt file

    def test_save_failure_is_swallowed(self, tmp_path):
        """Persistence must never crash the trading loop: an unwritable target
        is logged and swallowed, not raised."""
        import live.state as state_mod

        blocker = tmp_path / "blocker"
        blocker.write_text("i am a file, not a directory")
        orig = state_mod.STATE_FILE
        # Parent path component is a file → mkdir(parents=True) fails.
        state_mod.STATE_FILE = blocker / "nested" / "state.json"
        try:
            save_state(_make_rm_with_positions())  # must not raise
        finally:
            state_mod.STATE_FILE = orig
        assert not (blocker / "nested").exists()

    def test_malformed_entry_time_loads_as_none(self, tmp_path):
        """A corrupt entry_time string must degrade to None, not abort the load
        of an otherwise-valid position."""
        import live.state as state_mod

        path = tmp_path / "state.json"
        orig = state_mod.STATE_FILE
        state_mod.STATE_FILE = path
        try:
            save_state(_make_rm_with_positions())
        finally:
            state_mod.STATE_FILE = orig
        # Corrupt the persisted entry_time to a non-ISO string.
        data = json.loads(path.read_text())
        data["positions"]["BTC/USDT:USDT"]["entry_time"] = "not-a-timestamp"
        path.write_text(json.dumps(data))

        snap = load_snapshot(path)
        assert snap["positions"]["BTC/USDT:USDT"].entry_time is None

    def test_risk_controls_round_trip(self, tmp_path):
        rm = _make_rm_with_positions()
        rm._peak_equity = 15_000
        rm._daily_start = 13_000
        rm._halted = True
        rm._consec_losses = 3
        rm._symbol_daily_pnl["BTC/USDT:USDT"] = -250
        import live.state as state_mod

        path = tmp_path / "state.json"
        orig = state_mod.STATE_FILE
        state_mod.STATE_FILE = path
        try:
            save_state(rm, {"ETH/USDT:USDT": {"order_id": "PENDING"}})
            snapshot = load_snapshot(path)
        finally:
            state_mod.STATE_FILE = orig
        restored = RiskManager(equity=10_000)
        restored.restore_snapshot(snapshot["risk"])
        assert restored._peak_equity == 15_000
        assert restored._halted is True
        assert restored._consec_losses == 3
        assert snapshot["pending_entries"]["ETH/USDT:USDT"]["order_id"] == "PENDING"


class TestCorruptStateFailsSafe:
    """A corrupt state file is lost durable safety state (incl. the halt flag),
    not a fresh start: load_snapshot must fail *closed* — quarantine the bad file
    and return a halted snapshot so the trader cannot silently re-arm a tripped
    breaker and trade blind."""

    def test_corrupt_file_returns_halted_and_quarantines(self, tmp_path):
        path = tmp_path / "state.json"
        path.write_text("}{ not json", encoding="utf-8")
        snap = load_snapshot(path)
        assert snap["loaded_corrupt"] is True
        assert snap["risk"] == {"halted": True}
        assert snap["positions"] == {}
        # original moved aside, preserved, not left to be overwritten
        assert not path.exists()
        quarantined = list(tmp_path.glob("state.json.corrupt-*"))
        assert len(quarantined) == 1
        assert quarantined[0].read_text() == "}{ not json"

    def test_halted_snapshot_actually_halts_a_risk_manager(self, tmp_path):
        path = tmp_path / "state.json"
        path.write_text("garbage", encoding="utf-8")
        snap = load_snapshot(path)
        rm = RiskManager(equity=10_000)
        rm.restore_snapshot(snap["risk"])
        assert rm._halted is True

    def test_non_object_root_is_corrupt(self, tmp_path):
        path = tmp_path / "state.json"
        path.write_text("[1, 2, 3]", encoding="utf-8")
        assert load_snapshot(path)["loaded_corrupt"] is True

    def test_bad_risk_type_is_corrupt(self, tmp_path):
        path = tmp_path / "state.json"
        path.write_text('{"risk": "halted", "positions": {}}', encoding="utf-8")
        assert load_snapshot(path)["loaded_corrupt"] is True

    def test_unconstructable_position_is_corrupt(self, tmp_path):
        # A position dict with bogus fields can't build a Position → corruption,
        # not a silent partial load.
        path = tmp_path / "state.json"
        path.write_text(
            '{"positions": {"BTC/USDT:USDT": {"not_a_field": 1}}}', encoding="utf-8"
        )
        assert load_snapshot(path)["loaded_corrupt"] is True

    def test_missing_file_is_fresh_not_corrupt(self, tmp_path):
        snap = load_snapshot(tmp_path / "nope.json")
        assert "loaded_corrupt" not in snap
        assert snap["risk"] == {} and snap["positions"] == {}
