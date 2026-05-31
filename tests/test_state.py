"""
Tests for live/state.py — position persistence round-trips.
"""
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import pytest

from live.state import save_state, load_state, load_snapshot, clear_state
from risk.manager import RiskManager, Position
from config.settings import RiskParams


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
            assert save_state(rm) is True
        finally:
            state_mod.STATE_FILE = orig

        # Should not raise
        data = json.loads(path.read_text())
        assert "positions" in data
        assert "equity" in data
        assert "saved_at" in data

    def test_save_failure_returns_false_and_removes_temp_file(self, tmp_path):
        rm = _make_rm_with_positions()
        import live.state as state_mod
        blocked_parent = tmp_path / "not-a-directory"
        blocked_parent.write_text("file", encoding="utf-8")
        path = blocked_parent / "state.json"
        orig = state_mod.STATE_FILE
        state_mod.STATE_FILE = path
        try:
            assert save_state(rm) is False
            assert not path.with_suffix(".tmp").exists()
        finally:
            state_mod.STATE_FILE = orig

    def test_save_rejects_non_finite_json_values(self, tmp_path):
        rm = _make_rm_with_positions()
        rm.equity = float("nan")
        import live.state as state_mod
        path = tmp_path / "state.json"
        orig = state_mod.STATE_FILE
        state_mod.STATE_FILE = path
        try:
            assert save_state(rm) is False
            assert not path.exists()
            assert not path.with_suffix(".tmp").exists()
        finally:
            state_mod.STATE_FILE = orig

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
        snapshot = load_snapshot(path)
        assert snapshot["positions"] == {}
        assert snapshot["load_error"]

    @pytest.mark.parametrize(
        "payload",
        [
            [],
            {"positions": []},
            {"pending_entries": []},
            {"pending_closes": []},
            {"positions": {"BTC/USDT:USDT": []}},
        ],
    )
    def test_load_rejects_malformed_snapshot_containers(self, tmp_path, payload):
        path = tmp_path / "state.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        snapshot = load_snapshot(path)
        assert snapshot["positions"] == {}
        assert snapshot["load_error"]

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("side", "sideways"),
            ("entry", float("nan")),
            ("size", 0),
            ("sl_dist", -1),
            ("symbol", "ETH/USDT:USDT"),
            ("be_triggered", "yes"),
            ("entry_time", "not-a-timestamp"),
            ("entry_time", "2026-05-29T10:00:00"),
        ],
    )
    def test_load_rejects_invalid_position_payload(self, tmp_path, field, value):
        position = {
            "symbol": "BTC/USDT:USDT", "side": "long", "entry": 100.0,
            "sl": 90.0, "tp": 120.0, "size": 1.0, "entry_time": None,
            "sl_dist": 10.0, "best_price": 100.0, "be_triggered": False,
        }
        position[field] = value
        path = tmp_path / "state.json"
        path.write_text(json.dumps({"positions": {"BTC/USDT:USDT": position}}),
                        encoding="utf-8")
        snapshot = load_snapshot(path)
        assert snapshot["positions"] == {}
        assert snapshot["load_error"]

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
            save_state(rm, {"ETH/USDT:USDT": {
                "order_id": "PENDING", "side": "long", "entry": 100.0,
                "sl": 90.0, "tp": 120.0, "size": 1.0,
                "submitted_at": datetime.now(timezone.utc).isoformat(),
            }})
            snapshot = load_snapshot(path)
        finally:
            state_mod.STATE_FILE = orig
        restored = RiskManager(equity=10_000)
        restored.restore_snapshot(snapshot["risk"])
        assert restored._peak_equity == 15_000
        assert restored._halted is True
        assert restored._consec_losses == 3
        assert snapshot["pending_entries"]["ETH/USDT:USDT"]["order_id"] == "PENDING"

    @pytest.mark.parametrize(
        ("key", "journal"),
        [
            ("pending_entries", {"BTC": []}),
            ("pending_entries", {"BTC": {"order_id": "PENDING"}}),
            ("pending_entries", {"BTC": {
                "order_id": "PENDING", "side": "long", "entry": 100.0,
                "sl": 110.0, "tp": 120.0, "size": 1.0,
                "submitted_at": "2026-05-29T10:00:00+00:00",
            }}),
            ("pending_closes", {"BTC": {"submitted_at": "not-a-timestamp"}}),
        ],
    )
    def test_load_rejects_invalid_pending_journals(self, tmp_path, key, journal):
        path = tmp_path / "state.json"
        path.write_text(json.dumps({key: journal}), encoding="utf-8")
        snapshot = load_snapshot(path)
        assert snapshot["pending_entries"] == {}
        assert snapshot["pending_closes"] == {}
        assert snapshot["load_error"]
