"""
E2E #7 — Cross-restart state recovery.

A live daemon must survive a process restart without losing its book or its
safety state. This exercises the full persistence loop:

  * a running daemon's book + RiskManager snapshot are persisted to disk,
  * a fresh daemon constructed against the same ``state_path`` reloads them,
  * a halted (circuit-broken) daemon comes back **still halted** — an operator
    must explicitly resume, it must not silently start trading again,
  * startup reconciliation compares the persisted book to the live exchange.

All in-memory; no network.
"""

from __future__ import annotations

from datetime import datetime, timezone

from live.tsmom_daemon import TsmomDaemon
from live.tsmom_state import TsmomBook, load_book, save_book
from strategy.tsmom import TsmomParams
from tests.e2e.synth import FakeBroker, make_ohlcv

SYMBOL = "BTC_USDT_USDT"
EX_SYMBOL = "BTC/USDT:USDT"


def _params():
    return TsmomParams(lookback=48, vol_window=48, target_vol=0.20, max_leverage=1.0, rebalance=24)


def _new_daemon(tmp_path, broker, **kw):
    kw.setdefault(
        "data_provider", lambda: {SYMBOL: make_ohlcv(800, trend=0.0008, vol=0.004, seed=2)}
    )
    kw.setdefault("symbols", [SYMBOL])
    kw.setdefault("params", _params())
    kw.setdefault("state_path", tmp_path / "state.json")
    kw.setdefault("kill_switch_path", tmp_path / "k.kill")
    kw.setdefault("heartbeat_path", tmp_path / "hb.json")
    kw.setdefault("now_fn", lambda: datetime(2026, 5, 31, tzinfo=timezone.utc))
    kw.setdefault("install_signals", False)
    return TsmomDaemon(broker, **kw)


def test_book_survives_restart(tmp_path):
    state = tmp_path / "state.json"
    save_book(TsmomBook(positions={EX_SYMBOL: 5.0}, risk=None, last_rebalance="2026-05-30"), state)

    broker = FakeBroker(10_000.0, positions={EX_SYMBOL: {"contracts": 5.0, "side": "long"}})
    daemon = _new_daemon(tmp_path, broker, state_path=state)
    assert daemon.book.positions.get(EX_SYMBOL) == 5.0
    assert load_book(state).positions.get(EX_SYMBOL) == 5.0


def test_halted_daemon_resumes_halted(tmp_path):
    """A daemon that circuit-broke before the restart must come back halted and
    refuse to trade until explicitly resumed."""
    state = tmp_path / "state.json"
    save_book(
        TsmomBook(
            positions={EX_SYMBOL: 0.0}, risk={"halted": True}, last_rebalance="2026-05-30"
        ),
        state,
    )

    broker = FakeBroker(10_000.0)
    daemon = _new_daemon(tmp_path, broker, state_path=state)
    assert daemon.risk._halted is True
    ok, reason = daemon.breaker_check()
    assert ok is False  # still latched

    # Operator resumes; trading is allowed again.
    daemon.risk.resume()
    ok2, _ = daemon.breaker_check()
    assert ok2 is True


def test_reconcile_runs_against_live_book(tmp_path):
    """Startup reconciliation compares the persisted book to the exchange and
    returns one entry per book symbol (the live-vs-expected diff)."""
    state = tmp_path / "state.json"
    save_book(TsmomBook(positions={EX_SYMBOL: 5.0}, risk=None, last_rebalance="x"), state)

    # Exchange says the position is gone (e.g. manually closed during downtime).
    broker = FakeBroker(10_000.0, positions={})
    daemon = _new_daemon(tmp_path, broker, state_path=state)
    entries = daemon.reconcile()
    assert isinstance(entries, list)
    # The reconcile must surface the BTC symbol it was tracking.
    symbols = {
        getattr(e, "symbol", None) or (e[0] if isinstance(e, (tuple, list)) else None)
        for e in entries
    }
    assert EX_SYMBOL in symbols or any(EX_SYMBOL in str(e) for e in entries)
