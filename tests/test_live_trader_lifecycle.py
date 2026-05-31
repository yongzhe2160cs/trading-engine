"""Lifecycle / reconciliation tests for live/trader.py.

The live trader's hardest-to-get-right code is its *state machine* around
exchange reconciliation and pending-entry confirmation — the paths that decide,
after a crash or a partial fill, whether real money is tracked, orphaned, or
halted. These are unit-tested here by driving the individual methods with a
mock broker that exposes the full position/order lifecycle (no ccxt/network).

Complements test_live_trader.py, which covers the entry-sizing path.
"""

from __future__ import annotations

import pandas as pd
import pytest

import live.trader as lt
from config.settings import StrategyParams
from config.validate import ConfigError
from data.synthetic import make_gbm_series
from execution.broker import PositionQuery, PositionStatus
from live.state import clear_state, save_state
from live.trader import LiveTrader
from risk.manager import Position, RiskManager
from strategy.indicators import add_indicators

SYM = "BTC/USDT:USDT"
P = StrategyParams(adx_filter=False)


class StateBroker:
    """Mock broker exposing get_position_state + the order lifecycle.

    ``state``/``position`` drive get_position_state; ``orders`` maps an order id
    to the dict fetch_order returns. cancel_order/close_position record calls.
    """

    def __init__(self, equity=10_000.0, state=PositionStatus.CLOSED, position=None, orders=None):
        self._equity = equity
        self._state = state
        self._position = position
        self._orders = dict(orders or {})
        self.cancelled: list = []
        self.closed: list = []
        self.sl_updates: list = []

    def get_equity(self):
        return self._equity

    def get_position_state(self, symbol):
        return PositionQuery(self._state, self._position)

    def fetch_order(self, order_id, symbol):
        return self._orders.get(order_id, {})

    def cancel_order(self, symbol, order_id):
        self.cancelled.append((symbol, order_id))
        return True

    def close_position(self, symbol, side, size):
        self.closed.append((symbol, side, size))
        return {"id": "C"}

    def update_stop_loss(self, symbol, sl):
        self.sl_updates.append((symbol, sl))
        return True


def _signal_frame(signal=1, sl=float("nan"), tp=float("nan")):
    """A generate_signals replacement that forces the signal/SL/TP columns."""

    def _f(df, strat):
        return pd.DataFrame({"signal": signal, "sl_price": sl, "tp_price": tp}, index=df.index)

    return _f


def _pos(side="long", entry=100.0, sl=90.0, tp=120.0, size=1.0):
    return Position(
        symbol=SYM,
        side=side,
        entry=entry,
        sl=sl,
        tp=tp,
        size=size,
        sl_dist=abs(entry - sl),
        best_price=entry,
        be_triggered=False,
    )


def _pending(order_id="O1", side="long", submitted_at="2020-01-01T00:00:00+00:00"):
    return {
        "order_id": order_id,
        "side": side,
        "entry": 100.0,
        "sl": 90.0,
        "tp": 120.0,
        "size": 1.0,
        "submitted_at": submitted_at,
    }


@pytest.fixture
def make_trader(monkeypatch):
    """Factory: a LiveTrader on a fresh CLOSED broker (clean construction)."""
    monkeypatch.setattr(lt, "STRATEGY", P)

    def _factory(broker=None, symbols=(SYM,)):
        clear_state()
        return LiveTrader(symbols=list(symbols), broker=broker or StateBroker())

    return _factory


# ── _position_state: explicit broker state passthrough ──────────────────────


def test_position_state_uses_get_position_state(make_trader):
    pos = {"contracts": 2.0, "side": "long"}
    broker = StateBroker(state=PositionStatus.OPEN, position=pos)
    trader = make_trader(broker=broker)
    q = trader._position_state(SYM)
    assert q.status == PositionStatus.OPEN
    assert q.position == pos


# ── _confirm_pending: promote a filled entry into managed state ─────────────


def test_confirm_pending_registers_position_and_clears_pending(make_trader):
    broker = StateBroker()
    trader = make_trader(broker=broker)
    trader.pending_entries[SYM] = _pending()
    trader._confirm_pending(SYM, {"entryPrice": 101.0, "contracts": 1.0})

    assert SYM not in trader.pending_entries
    pos = trader.risk.open_positions[SYM]
    assert pos.side == "long"
    assert pos.entry == pytest.approx(101.0)  # adopted the live fill price
    # cancel_order is called to clear any unfilled remainder of the limit.
    assert broker.cancelled == [(SYM, "O1")]


def test_confirm_pending_falls_back_to_pending_values(make_trader):
    # When the live position omits price/size, the pending order's own values
    # are used so the managed position is never left with NaN/zero.
    trader = make_trader(broker=StateBroker())
    trader.pending_entries[SYM] = _pending()
    trader._confirm_pending(SYM, {})  # empty live position
    pos = trader.risk.open_positions[SYM]
    assert pos.entry == pytest.approx(100.0)
    assert pos.size == pytest.approx(1.0)


# ── _sync_pending_entries: the fill/cancel/stale state machine ──────────────


def test_pending_promoted_when_exchange_shows_open(make_trader):
    broker = StateBroker(
        state=PositionStatus.OPEN, position={"entryPrice": 101.0, "contracts": 1.0}
    )
    trader = make_trader(broker=broker)
    trader.pending_entries[SYM] = _pending()
    trader._sync_pending_entries()
    assert SYM not in trader.pending_entries
    assert SYM in trader.risk.open_positions


def test_pending_kept_when_exchange_state_unknown(make_trader):
    trader = make_trader(broker=StateBroker(state=PositionStatus.UNKNOWN))
    trader.pending_entries[SYM] = _pending()
    trader._sync_pending_entries()
    assert SYM in trader.pending_entries  # can't decide → hold


def test_pending_dropped_when_order_canceled(make_trader):
    broker = StateBroker(state=PositionStatus.CLOSED, orders={"O1": {"status": "canceled"}})
    trader = make_trader(broker=broker)
    trader.pending_entries[SYM] = _pending()
    trader._sync_pending_entries()
    assert SYM not in trader.pending_entries
    assert SYM not in trader.risk.open_positions


def test_pending_filled_but_no_position_halts(make_trader, monkeypatch):
    # The dangerous case: the order filled but no live position is visible. The
    # trader must halt and alert rather than silently lose track of the fill.
    sent: list = []
    monkeypatch.setattr(lt, "notify", lambda msg, level=None: sent.append((msg, level)))
    broker = StateBroker(state=PositionStatus.CLOSED, orders={"O1": {"status": "filled"}})
    trader = make_trader(broker=broker)
    trader.pending_entries[SYM] = _pending()
    trader._sync_pending_entries()
    assert SYM not in trader.pending_entries
    assert trader.risk._halted is True
    assert any(level == "critical" for _, level in sent)


def test_stale_unfilled_entry_is_cancelled(make_trader):
    # An order resting past the TTL with no fill must be cancelled and dropped.
    broker = StateBroker(state=PositionStatus.CLOSED, orders={"O1": {"status": "open"}})
    trader = make_trader(broker=broker)
    trader.pending_entries[SYM] = _pending(submitted_at="2020-01-01T00:00:00+00:00")
    trader._sync_pending_entries()
    assert broker.cancelled == [(SYM, "O1")]
    assert SYM not in trader.pending_entries


# ── _sync_with_exchange: startup reconciliation branches ────────────────────


def test_sync_clears_stale_local_position(make_trader):
    # We think we hold a position but the exchange shows none → clear it.
    trader = make_trader(broker=StateBroker(state=PositionStatus.CLOSED))
    trader.risk.open_positions[SYM] = _pos()
    trader._sync_with_exchange()
    assert SYM not in trader.risk.open_positions


def test_sync_preserves_local_on_unknown_state(make_trader):
    trader = make_trader(broker=StateBroker(state=PositionStatus.CLOSED))
    trader.risk.open_positions[SYM] = _pos()
    trader.broker = StateBroker(state=PositionStatus.UNKNOWN)
    trader._sync_with_exchange()
    assert SYM in trader.risk.open_positions  # outage → keep local truth


def test_sync_halts_on_orphan_position(make_trader, monkeypatch):
    # Exchange has a position we have no record of and no pending entry for →
    # orphan: halt and require manual review.
    sent: list = []
    monkeypatch.setattr(lt, "notify", lambda msg, level=None: sent.append((msg, level)))
    trader = make_trader(broker=StateBroker(state=PositionStatus.CLOSED))
    trader.broker = StateBroker(
        state=PositionStatus.OPEN, position={"contracts": 3.0, "side": "long"}
    )
    trader._sync_with_exchange()
    assert trader.risk._halted is True
    assert any(level == "critical" for _, level in sent)


def test_sync_confirms_pending_orphan(make_trader):
    # An exchange position with a matching pending entry is a fill, not an
    # orphan → confirm it into managed state.
    trader = make_trader(broker=StateBroker(state=PositionStatus.CLOSED))
    trader.broker = StateBroker(
        state=PositionStatus.OPEN, position={"entryPrice": 101.0, "contracts": 1.0}
    )
    trader.pending_entries[SYM] = _pending()
    trader._sync_with_exchange()
    assert SYM in trader.risk.open_positions
    assert SYM not in trader.pending_entries
    assert trader.risk._halted is False


# ── _tick: equity refresh + heartbeat ───────────────────────────────────────


def test_tick_updates_equity_and_beats(make_trader, monkeypatch):
    beats: list = []
    monkeypatch.setattr(lt, "write_heartbeat", lambda status: beats.append(status))
    monkeypatch.setattr(lt, "record_from_trader", lambda *a, **k: None)
    broker = StateBroker(equity=12_345.0)
    trader = make_trader(broker=broker, symbols=[])  # no symbols → skip data fetch
    trader._tick()
    assert trader.risk.equity == pytest.approx(12_345.0)
    assert len(beats) == 1
    assert beats[0]["equity"] == pytest.approx(12_345.0)
    assert beats[0]["open_positions"] == 0


def test_tick_metrics_failure_does_not_break_loop(make_trader, monkeypatch):
    # A metrics-recording failure must never propagate out of _tick.
    monkeypatch.setattr(lt, "write_heartbeat", lambda status: None)

    def boom(*a, **k):
        raise RuntimeError("db down")

    monkeypatch.setattr(lt, "record_from_trader", boom)
    trader = make_trader(broker=StateBroker(), symbols=[])
    trader._tick()  # must not raise


# ── _sync_pending_closes: TTL / retry logic (regression for issue #211) ──────


def _pending_close(submitted_at="2099-01-01T00:00:00+00:00"):
    """A pending-close record with a far-future (not-yet-stale) timestamp."""
    return {"submitted_at": submitted_at}


def test_fresh_pending_close_is_not_cleared(make_trader):
    """A close submitted recently stays in pending_closes until the position
    confirms as closed — the TTL must not fire on a fresh order."""
    # Start with CLOSED so __init__ doesn't trigger the orphan-halt path,
    # then switch state to OPEN for the actual test (same pattern as
    # test_sync_preserves_local_on_unknown_state).
    broker = StateBroker(state=PositionStatus.CLOSED)
    trader = make_trader(broker=broker)
    broker._state = PositionStatus.OPEN
    trader.pending_closes[SYM] = _pending_close()  # far-future → age < TTL
    trader._sync_pending_closes()
    assert SYM in trader.pending_closes


def test_stale_pending_close_open_position_is_cleared(make_trader):
    """The core regression: a market close submitted long ago but the exchange
    still shows OPEN → clear pending_closes so the next tick retries.
    Regression for issue #211."""
    broker = StateBroker(state=PositionStatus.CLOSED)
    trader = make_trader(broker=broker)
    broker._state = PositionStatus.OPEN
    trader.pending_closes[SYM] = _pending_close(submitted_at="2020-01-01T00:00:00+00:00")
    trader._sync_pending_closes()
    assert SYM not in trader.pending_closes


def test_stale_pending_close_already_closed_is_cleared(make_trader):
    """If the exchange confirms CLOSED during TTL check, also clear the stale
    marker — the normal _process_symbol path can then run _record_close."""
    broker = StateBroker(state=PositionStatus.CLOSED)
    trader = make_trader(broker=broker)
    trader.pending_closes[SYM] = _pending_close(submitted_at="2020-01-01T00:00:00+00:00")
    trader._sync_pending_closes()
    assert SYM not in trader.pending_closes


def test_stale_pending_close_unknown_state_is_held(make_trader):
    """Exchange unavailable during TTL check → keep pending_closes to avoid a
    double-close when connectivity returns."""
    broker = StateBroker(state=PositionStatus.CLOSED)
    trader = make_trader(broker=broker)
    broker._state = PositionStatus.UNKNOWN
    trader.pending_closes[SYM] = _pending_close(submitted_at="2020-01-01T00:00:00+00:00")
    trader._sync_pending_closes()
    assert SYM in trader.pending_closes


def test_corrupt_submitted_at_is_cleared(make_trader):
    """A corrupt submitted_at (e.g. truncated state file) should not crash or
    permanently block the close path — treat it as a stale entry and drop it."""
    broker = StateBroker(state=PositionStatus.CLOSED)
    trader = make_trader(broker=broker)
    trader.pending_closes[SYM] = {"submitted_at": "NOT_A_TIMESTAMP"}
    trader._sync_pending_closes()
    assert SYM not in trader.pending_closes


# ── request_stop ─────────────────────────────────────────────────────────────


def test_request_stop_sets_flag(make_trader):
    trader = make_trader(broker=StateBroker())
    lt._running = True
    trader.request_stop()
    assert lt._running is False


# ── run() loop: tick error is contained, loop shuts down cleanly ────────────


def test_run_contains_tick_error_then_stops(make_trader, monkeypatch):
    monkeypatch.setattr(lt, "clear_heartbeat", lambda: None)
    errors: list = []
    monkeypatch.setattr(lt, "alert_error", lambda ctx, msg: errors.append((ctx, msg)))
    trader = make_trader(broker=StateBroker(), symbols=[])

    def boom():
        raise RuntimeError("tick fail")

    trader._tick = boom
    # The first inter-tick sleep stops the loop, so we run exactly one tick.
    monkeypatch.setattr(lt.time, "sleep", lambda _s: trader.request_stop())
    lt._running = True
    trader.run()

    assert errors and errors[0][0] == "tick"  # error was caught + alerted, not raised


# ── construction guards ──────────────────────────────────────────────────────


def test_construction_raises_on_invalid_config(monkeypatch):
    monkeypatch.setattr(lt, "STRATEGY", P)
    monkeypatch.setattr(lt, "print_validation_report", lambda s, r: False)
    clear_state()
    with pytest.raises(ConfigError):
        LiveTrader(symbols=[SYM], broker=StateBroker())


def test_construction_restores_saved_positions(monkeypatch):
    monkeypatch.setattr(lt, "STRATEGY", P)
    clear_state()
    rm = RiskManager(equity=10_000.0)
    rm.open_positions[SYM] = _pos()
    save_state(rm, {}, {})
    # Exchange still shows the position open → restored state is kept (not cleared).
    broker = StateBroker(state=PositionStatus.OPEN, position={"contracts": 1.0, "side": "long"})
    trader = LiveTrader(symbols=[SYM], broker=broker)
    assert SYM in trader.risk.open_positions
    clear_state()


# ── run_live entry point ─────────────────────────────────────────────────────


def test_run_live_runs_preflight_then_starts(monkeypatch):
    monkeypatch.setattr(lt, "STRATEGY", P)
    clear_state()
    calls: dict = {}

    class FakeLiveBroker:
        def __init__(self, testnet=True):
            calls["testnet"] = testnet

        def get_equity(self):
            return 10_000.0

        def get_position_state(self, symbol):
            return PositionQuery(PositionStatus.CLOSED)

    monkeypatch.setattr(lt, "Broker", FakeLiveBroker)
    monkeypatch.setattr(
        "live.preflight.assert_preflight", lambda b: calls.setdefault("preflight", True)
    )
    monkeypatch.setattr(lt.LiveTrader, "run", lambda self: calls.setdefault("ran", True))

    lt.run_live(testnet=True, preflight=True)

    assert calls.get("preflight") is True
    assert calls.get("ran") is True


# ── _process_symbol guards ───────────────────────────────────────────────────


def test_process_symbol_handles_fetch_failure(make_trader, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("network down")

    monkeypatch.setattr(lt, "fetch_ohlcv", boom)
    trader = make_trader(broker=StateBroker())
    trader._process_symbol(SYM)  # swallowed → no crash, no order


def test_process_symbol_short_circuits_on_pending(make_trader, monkeypatch):
    # A still-pending entry (exchange state UNKNOWN keeps it pending) must
    # short-circuit processing before any entry/exit logic.
    raw = make_gbm_series(days=60, seed=7)
    monkeypatch.setattr(lt, "fetch_ohlcv", lambda *a, **k: raw)
    trader = make_trader(broker=StateBroker(state=PositionStatus.UNKNOWN))
    trader.pending_entries[SYM] = _pending(submitted_at="2099-01-01T00:00:00+00:00")
    trader._process_symbol(SYM)
    assert SYM in trader.pending_entries


def test_process_symbol_alerts_on_breaker_block(make_trader, monkeypatch):
    raw = make_gbm_series(days=60, seed=7)
    monkeypatch.setattr(lt, "fetch_ohlcv", lambda *a, **k: raw)
    fired: list = []
    monkeypatch.setattr(lt, "alert_circuit_breaker", lambda reason, pct: fired.append(reason))
    trader = make_trader(broker=StateBroker())
    # Force a daily-loss breaker: -10% on the day, well past the 3% limit.
    trader.risk._daily_start = 10_000.0
    trader.risk.equity = 9_000.0
    trader._process_symbol(SYM)
    assert fired and "daily" in fired[0]


# ── manage open position: signal flip + trailing stop ───────────────────────


def test_signal_flip_submits_manual_close(make_trader, monkeypatch):
    raw = make_gbm_series(days=60, seed=7)
    monkeypatch.setattr(lt, "fetch_ohlcv", lambda *a, **k: raw)
    monkeypatch.setattr(lt, "generate_signals", _signal_frame(signal=-1))  # flip vs long
    trader = make_trader(broker=StateBroker())  # clean (flat) construction
    broker = StateBroker(state=PositionStatus.OPEN, position={"contracts": 1.0, "side": "long"})
    trader.broker = broker
    trader.risk.open_positions[SYM] = _pos(side="long")
    trader._process_symbol(SYM)
    assert broker.closed  # a close order was submitted
    assert SYM in trader.pending_closes


def test_trailing_stop_raises_sl_on_favourable_move(make_trader, monkeypatch):
    raw = make_gbm_series(days=60, seed=7)
    monkeypatch.setattr(lt, "fetch_ohlcv", lambda *a, **k: raw)
    # signal=1 (no flip for a long) so the trailing-stop branch runs.
    monkeypatch.setattr(lt, "generate_signals", _signal_frame(signal=1))
    cc = float(add_indicators(raw, P).iloc[-1]["close"])
    trader = make_trader(broker=StateBroker())
    broker = StateBroker(state=PositionStatus.OPEN, position={"contracts": 1.0, "side": "long"})
    trader.broker = broker
    # Entry far below current price → break-even armed and the trail moves up.
    trader.risk.open_positions[SYM] = _pos(side="long", entry=cc * 0.5, sl=cc * 0.5 * 0.99)
    trader._process_symbol(SYM)
    assert broker.sl_updates  # SL trailed upward


def test_trailing_stop_lowers_sl_for_short(make_trader, monkeypatch):
    raw = make_gbm_series(days=60, seed=7)
    monkeypatch.setattr(lt, "fetch_ohlcv", lambda *a, **k: raw)
    # signal=-1 (no flip for a short) so the short trailing branch runs.
    monkeypatch.setattr(lt, "generate_signals", _signal_frame(signal=-1))
    cc = float(add_indicators(raw, P).iloc[-1]["close"])
    trader = make_trader(broker=StateBroker())
    broker = StateBroker(state=PositionStatus.OPEN, position={"contracts": 1.0, "side": "short"})
    trader.broker = broker
    # Entry far above current price → a profitable short; break-even arms and
    # the trail ratchets the stop down.
    trader.risk.open_positions[SYM] = _pos(side="short", entry=cc * 2.0, sl=cc * 2.0 * 1.01)
    trader._process_symbol(SYM)
    assert broker.sl_updates  # SL trailed downward


# ── entry guards (no order should be placed) ────────────────────────────────


def test_entry_skipped_when_sl_tp_nan(make_trader, monkeypatch):
    raw = make_gbm_series(days=60, seed=7)
    monkeypatch.setattr(lt, "fetch_ohlcv", lambda *a, **k: raw)
    monkeypatch.setattr(lt, "generate_signals", _signal_frame(signal=1))  # sl/tp NaN
    trader = make_trader(broker=StateBroker())
    trader._process_symbol(SYM)
    assert SYM not in trader.pending_entries


def test_entry_skipped_on_bad_rrr(make_trader, monkeypatch):
    raw = make_gbm_series(days=60, seed=7)
    cc = float(add_indicators(raw, P).iloc[-1]["open"])
    monkeypatch.setattr(lt, "fetch_ohlcv", lambda *a, **k: raw)
    monkeypatch.setattr(lt, "generate_signals", _signal_frame(1, cc * 0.99, cc * 1.001))
    trader = make_trader(broker=StateBroker())
    monkeypatch.setattr(trader.risk, "check_rrr", lambda *a, **k: False)
    trader._process_symbol(SYM)
    assert SYM not in trader.pending_entries


def test_entry_skipped_when_size_nonpositive(make_trader, monkeypatch):
    raw = make_gbm_series(days=60, seed=7)
    cc = float(add_indicators(raw, P).iloc[-1]["open"])
    monkeypatch.setattr(lt, "fetch_ohlcv", lambda *a, **k: raw)
    monkeypatch.setattr(lt, "generate_signals", _signal_frame(1, cc * 0.95, cc * 1.10))
    trader = make_trader(broker=StateBroker())
    monkeypatch.setattr(trader.risk, "check_rrr", lambda *a, **k: True)
    monkeypatch.setattr(trader.risk, "size_position", lambda *a, **k: 0.0)
    trader._process_symbol(SYM)
    assert SYM not in trader.pending_entries


def test_post_only_path_used_when_enabled(monkeypatch):
    monkeypatch.setattr(lt, "STRATEGY", P)
    clear_state()
    raw = make_gbm_series(days=60, seed=7)
    cc = float(add_indicators(raw, P).iloc[-1]["open"])
    monkeypatch.setattr(lt, "fetch_ohlcv", lambda *a, **k: raw)
    monkeypatch.setattr(lt, "generate_signals", _signal_frame(1, cc * 0.95, cc * 1.20))
    trader = LiveTrader(symbols=[SYM], broker=StateBroker(), post_only=True)
    monkeypatch.setattr(trader.risk, "check_rrr", lambda *a, **k: True)
    monkeypatch.setattr(trader.risk, "size_position", lambda *a, **k: 0.01)
    # Stub the per-symbol post-only state machine so it reports an immediate fill.
    monkeypatch.setattr(trader._po_executors[SYM], "execute", lambda *a, **k: {"id": "PO1"})
    trader._process_symbol(SYM)
    assert trader.pending_entries.get(SYM, {}).get("order_id") == "PO1"
    clear_state()


# ── module-level signal handler + per-symbol tick fan-out ───────────────────


def test_handle_sigterm_stops_running():
    lt._running = True
    lt._handle_sigterm(15, None)
    assert lt._running is False


def test_tick_processes_each_symbol(make_trader, monkeypatch):
    monkeypatch.setattr(lt, "write_heartbeat", lambda status: None)
    monkeypatch.setattr(lt, "record_from_trader", lambda *a, **k: None)
    trader = make_trader(broker=StateBroker())
    seen: list = []
    trader._process_symbol = seen.append
    trader._tick()
    assert seen == [SYM]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
