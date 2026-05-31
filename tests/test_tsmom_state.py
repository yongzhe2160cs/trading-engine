"""Tests for live/tsmom_state.py — TSMOM daemon cross-restart persistence.

Round-trip coverage lives in test_tsmom_daemon.py; this file pins the
robustness branches that protect a live daemon from a bad write, a corrupt
state file, or a missing file on clear — none of which may ever raise.
"""

from __future__ import annotations

from live.tsmom_state import TsmomBook, clear_book, load_book, save_book


def test_save_failure_is_swallowed(tmp_path):
    # Persistence must never crash the daemon: an unwritable target (parent path
    # component is a file) is logged and swallowed, not raised.
    blocker = tmp_path / "blocker"
    blocker.write_text("i am a file")
    bad = blocker / "nested" / "tsmom_state.json"
    save_book(TsmomBook(positions={"BTC/USDT:USDT": 1.0}), bad)  # must not raise
    assert not (blocker / "nested").exists()


def test_load_corrupt_file_returns_fresh_book(tmp_path):
    p = tmp_path / "tsmom_state.json"
    p.write_text("}{ not json", encoding="utf-8")
    book = load_book(p)
    assert isinstance(book, TsmomBook)
    assert book.positions == {} and book.last_rebalance is None


def test_load_missing_file_returns_fresh_book(tmp_path):
    book = load_book(tmp_path / "nope.json")
    assert book.positions == {} and book.risk == {}


def test_clear_book_removes_existing_file(tmp_path):
    p = tmp_path / "tsmom_state.json"
    save_book(TsmomBook(positions={"ETH/USDT:USDT": -2.0}), p)
    assert p.exists()
    clear_book(p)
    assert not p.exists()


def test_clear_book_absent_file_is_noop(tmp_path):
    # Clearing a non-existent file must be a safe no-op (no error).
    clear_book(tmp_path / "never_written.json")


def test_round_trip_coerces_position_types(tmp_path):
    # load_book must coerce JSON-stringified position values back to floats and
    # preserve the risk snapshot, last_rebalance and equity.
    p = tmp_path / "tsmom_state.json"
    save_book(
        TsmomBook(
            positions={"BTC/USDT:USDT": 1.5, "ETH/USDT:USDT": -0.25},
            risk={"halted": True, "peak_equity": 10_000.0},
            last_rebalance="2026-05-30",
            equity=9_800.0,
        ),
        p,
    )
    book = load_book(p)
    assert book.positions == {"BTC/USDT:USDT": 1.5, "ETH/USDT:USDT": -0.25}
    assert all(isinstance(v, float) for v in book.positions.values())
    assert book.risk["halted"] is True
    assert book.last_rebalance == "2026-05-30"
    assert book.equity == 9_800.0
    assert book.saved_at is not None  # stamped on save
