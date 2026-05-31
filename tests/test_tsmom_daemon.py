"""Tests for the guarded TSMOM daily-rebalance daemon.

Covers the four new live-path capabilities: the daily loop, cross-restart state
persistence, RiskManager circuit breakers (daily-loss / max-drawdown / manual
halt / kill-switch file), and startup reconciliation against the exchange. All
exchange interaction goes through an in-memory FakeBroker.
"""

from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from execution.broker import PositionQuery, PositionStatus
from live.tsmom_daemon import TsmomDaemon, _signed_contracts
from live.tsmom_state import TsmomBook, load_book, save_book
from risk.manager import RiskManager

SYMBOL = "BTC_USDT_USDT"
EX_SYMBOL = "BTC/USDT:USDT"


class FakeBroker:
    """In-memory broker: configurable equity + per-exchange-symbol positions."""

    def __init__(self, equity=10_000.0, positions=None):
        self._equity = equity
        # exchange-symbol -> {"contracts": float, "side": "long"|"short"}
        self._positions = dict(positions or {})
        self.market_orders: list = []
        self.closes: list = []

    def get_equity(self):
        return self._equity

    def get_position_state(self, symbol):
        pos = self._positions.get(symbol)
        if pos is None:
            return PositionQuery(PositionStatus.CLOSED)
        return PositionQuery(PositionStatus.OPEN, position=pos)

    def place_market_order(self, symbol, side, size, reduce_only=False):
        self.market_orders.append((symbol, side, size))
        return {"id": "mkt"}

    def close_position(self, symbol, side, size):
        self.closes.append((symbol, side, size))
        self._positions.pop(symbol, None)
        return {"id": "close"}


class UnknownBroker(FakeBroker):
    def get_position_state(self, symbol):
        return PositionQuery(PositionStatus.UNKNOWN, error="boom")


class RaisingEquityBroker(FakeBroker):
    """Broker whose equity endpoint is down (raises)."""

    def get_equity(self):
        raise RuntimeError("equity api down")


class FailCloseBroker(FakeBroker):
    """Broker that accepts a close request but the exchange rejects it."""

    def close_position(self, symbol, side, size):
        self.closes.append((symbol, side, size))
        return None  # falsy → flatten treats it as a failed order


def _trend(periods=1100):
    idx = pd.date_range("2025-01-01", periods=periods, freq="1h", tz="UTC")
    close = pd.Series(np.linspace(100, 200, len(idx)), index=idx)
    return pd.DataFrame({"close": close})


def _data_provider():
    return {SYMBOL: _trend()}


def _exploding_provider():
    raise AssertionError("data_provider must not be called when a breaker blocks")


def _daemon(tmp_path, broker, **kw):
    """Construct a daemon with tmp persistence paths and signals disabled."""
    kw.setdefault("data_provider", _data_provider)
    kw.setdefault("symbols", [SYMBOL])
    kw.setdefault("state_path", tmp_path / "tsmom_state.json")
    kw.setdefault("kill_switch_path", tmp_path / "tsmom.kill")
    kw.setdefault("heartbeat_path", tmp_path / "hb.json")
    kw.setdefault("install_signals", False)
    return TsmomDaemon(broker, **kw)


def _ns(max_daily_loss=0.99, max_total_dd=0.99, max_open_trades=99):
    return SimpleNamespace(
        max_daily_loss=max_daily_loss,
        max_total_dd=max_total_dd,
        max_open_trades=max_open_trades,
        max_portfolio_heat=0,
        max_consec_losses=0,
        max_symbol_daily_loss=None,
    )


# ── signed-contracts helper ────────────────────────────────────────────────


def test_signed_contracts_sign():
    assert _signed_contracts({"contracts": 3, "side": "long"}) == 3.0
    assert _signed_contracts({"contracts": 3, "side": "short"}) == -3.0
    assert _signed_contracts(None) == 0.0


# ── state persistence (save/load round-trip) ───────────────────────────────


def test_book_round_trip(tmp_path):
    p = tmp_path / "s.json"
    book = TsmomBook(positions={EX_SYMBOL: 1.5}, risk={"halted": True}, last_rebalance="2026-05-30")
    save_book(book, p)
    loaded = load_book(p)
    assert loaded.positions == {EX_SYMBOL: 1.5}
    assert loaded.risk == {"halted": True}
    assert loaded.last_rebalance == "2026-05-30"
    assert loaded.saved_at is not None


def test_load_missing_returns_empty(tmp_path):
    assert load_book(tmp_path / "nope.json").positions == {}


# ── rebalance persists book + breaker snapshot ─────────────────────────────


def test_rebalance_persists_book(tmp_path):
    broker = FakeBroker()
    daemon = _daemon(tmp_path, broker, now_fn=lambda: datetime(2026, 5, 30, tzinfo=timezone.utc))
    result = daemon.rebalance_once()

    assert result["reason"] == ""
    assert result["orders"], "a trending market from flat must produce an entry order"
    # Book + last_rebalance persisted to disk and reload-able.
    reloaded = load_book(tmp_path / "tsmom_state.json")
    assert reloaded.last_rebalance == "2026-05-30"
    assert EX_SYMBOL in reloaded.positions and reloaded.positions[EX_SYMBOL] > 0
    assert "peak_equity" in reloaded.risk  # RiskManager snapshot persisted too


# ── cross-restart reload ───────────────────────────────────────────────────


def test_reload_restores_halt_and_book(tmp_path):
    # Persist a halted book whose position matches the exchange (so reconcile is a no-op).
    p = tmp_path / "tsmom_state.json"
    save_book(
        TsmomBook(
            positions={EX_SYMBOL: 2.0},
            risk={"equity": 9000.0, "peak_equity": 10000.0, "halted": True},
            last_rebalance="2026-05-29",
        ),
        p,
    )
    broker = FakeBroker(positions={EX_SYMBOL: {"contracts": 2.0, "side": "long"}})
    daemon = _daemon(tmp_path, broker, state_path=p)

    assert daemon.risk._halted is True
    assert daemon.book.positions[EX_SYMBOL] == 2.0
    assert daemon.book.last_rebalance == "2026-05-29"


# ── startup reconciliation ─────────────────────────────────────────────────


def test_reconcile_adopts_exchange_on_mismatch(tmp_path):
    save_book(TsmomBook(positions={EX_SYMBOL: 1.0}), tmp_path / "tsmom_state.json")
    broker = FakeBroker(positions={EX_SYMBOL: {"contracts": 2.0, "side": "long"}})
    daemon = _daemon(tmp_path, broker)  # reconcile runs in __init__

    assert daemon.book.positions[EX_SYMBOL] == 2.0  # trusted the exchange


def test_reconcile_clears_stale_local(tmp_path):
    save_book(TsmomBook(positions={EX_SYMBOL: 5.0}), tmp_path / "tsmom_state.json")
    broker = FakeBroker(positions={})  # exchange flat
    daemon = _daemon(tmp_path, broker)
    # Construction already reconciled the stale +5.0 down to flat.
    assert daemon.book.positions[EX_SYMBOL] == 0.0
    # Re-introduce the mismatch to confirm the reported action.
    daemon.book.positions[EX_SYMBOL] = 5.0
    results = {r.symbol: r for r in daemon.reconcile()}
    assert results[EX_SYMBOL].action == "adopt_exchange"
    assert daemon.book.positions[EX_SYMBOL] == 0.0


def test_reconcile_unknown_keeps_persisted(tmp_path):
    save_book(TsmomBook(positions={EX_SYMBOL: 3.0}), tmp_path / "tsmom_state.json")
    daemon = _daemon(tmp_path, UnknownBroker())
    results = {r.symbol: r for r in daemon.reconcile()}

    assert daemon.book.positions[EX_SYMBOL] == 3.0  # unchanged
    assert results[EX_SYMBOL].action == "unknown"


# ── circuit breakers ───────────────────────────────────────────────────────


def test_kill_switch_blocks_and_flattens(tmp_path):
    broker = FakeBroker(positions={EX_SYMBOL: {"contracts": 4.0, "side": "long"}})
    daemon = _daemon(tmp_path, broker, execute=True, data_provider=_exploding_provider)
    (tmp_path / "tsmom.kill").write_text("stop")  # arm the kill-switch

    result = daemon.rebalance_once()

    assert "kill-switch" in result["reason"]
    assert result["orders"] == []
    assert broker.closes == [(EX_SYMBOL, "long", 4.0)]  # flattened
    assert daemon.book.positions[EX_SYMBOL] == 0.0


def test_manual_halt_blocks(tmp_path):
    broker = FakeBroker()
    risk = RiskManager(equity=10_000.0)
    risk._halted = True  # latched breaker from a previous session
    daemon = _daemon(tmp_path, broker, risk=risk, data_provider=_exploding_provider)

    result = daemon.rebalance_once()
    assert result["reason"] == "manual halt"
    assert result["orders"] == []


def test_daily_loss_breaker_blocks(tmp_path):
    risk = RiskManager(equity=10_000.0, params=_ns(max_daily_loss=0.05))
    risk.update_equity(10_000.0)  # establish today's baseline before the drop
    broker = FakeBroker(equity=9_000.0)  # -10% on the day
    daemon = _daemon(tmp_path, broker, risk=risk, data_provider=_exploding_provider)

    result = daemon.rebalance_once()
    assert result["reason"] == "daily loss limit"
    assert daemon.risk._halted is True


def test_drawdown_breaker_blocks(tmp_path):
    risk = RiskManager(equity=10_000.0, params=_ns(max_total_dd=0.10))
    risk.update_equity(12_000.0)  # establish a peak
    broker = FakeBroker(equity=10_000.0)  # ~16.7% drawdown from peak
    daemon = _daemon(tmp_path, broker, risk=risk, data_provider=_exploding_provider)

    result = daemon.rebalance_once()
    assert result["reason"] == "max drawdown"
    assert daemon.risk._halted is True


# ── scheduling math ────────────────────────────────────────────────────────


def test_seconds_until_next_before_window(tmp_path):
    daemon = _daemon(tmp_path, FakeBroker(), rebalance_hour_utc=12)
    now = datetime(2026, 5, 30, 10, 0, tzinfo=timezone.utc)
    assert daemon.seconds_until_next(now) == 2 * 3600


def test_seconds_until_next_due_now(tmp_path):
    daemon = _daemon(tmp_path, FakeBroker(), rebalance_hour_utc=12)
    now = datetime(2026, 5, 30, 13, 0, tzinfo=timezone.utc)
    assert daemon.seconds_until_next(now) == 0.0  # missed/at window, not done today


def test_seconds_until_next_done_today_waits_for_tomorrow(tmp_path):
    daemon = _daemon(tmp_path, FakeBroker(), rebalance_hour_utc=12)
    daemon.book.last_rebalance = "2026-05-30"
    now = datetime(2026, 5, 30, 13, 0, tzinfo=timezone.utc)
    assert daemon.seconds_until_next(now) == 23 * 3600


# ── daily loop fires once then stops ───────────────────────────────────────


def test_run_loop_fires_once_then_stops(tmp_path):
    broker = FakeBroker()
    calls = {"n": 0}

    def provider():
        calls["n"] += 1
        return {SYMBOL: _trend()}

    now = datetime(2026, 5, 30, 12, 0, tzinfo=timezone.utc)
    daemon = _daemon(
        tmp_path,
        broker,
        data_provider=provider,
        rebalance_hour_utc=12,
        now_fn=lambda: now,
    )

    # First window is due (wait==0) → rebalance fires; afterwards last_rebalance is
    # today so the loop sleeps, and our sleep_fn stops it on the first call.
    daemon._sleep = lambda _s: daemon.request_stop()
    daemon.run()

    assert calls["n"] == 1
    assert daemon.book.last_rebalance == "2026-05-30"


def test_stop_before_any_fire(tmp_path):
    # Window is in the future → loop should sleep then stop without rebalancing.
    broker = FakeBroker()
    now = datetime(2026, 5, 30, 8, 0, tzinfo=timezone.utc)
    daemon = _daemon(
        tmp_path,
        broker,
        data_provider=_exploding_provider,
        rebalance_hour_utc=12,
        now_fn=lambda: now,
    )
    daemon._sleep = lambda _s: daemon.request_stop()
    daemon.run()  # _exploding_provider would raise if a rebalance fired
    assert daemon.book.last_rebalance is None


# ── sizing-mode / dynamic-risk wiring (PR: connect #116 to the live path) ────


def test_default_sizing_is_equal_and_backward_compatible(tmp_path):
    # An unconfigured daemon must keep the historical equal-weight, no-overlay
    # behaviour so existing deployments are unaffected.
    daemon = _daemon(tmp_path, FakeBroker())
    assert daemon.sizing_mode == "equal"
    assert daemon.dynamic_risk is False
    assert daemon.trader.sizing_mode == "equal"
    assert daemon.trader.dynamic_risk is False


def test_daemon_forwards_sizing_knobs_to_trader(tmp_path):
    daemon = _daemon(
        tmp_path,
        FakeBroker(),
        sizing_mode="risk-parity",
        dynamic_risk=True,
        weight_window=480,
        w_max=0.4,
        turnover_lambda=0.25,
    )
    t = daemon.trader
    assert t.sizing_mode == "risk-parity"
    assert t.dynamic_risk is True
    assert t.weight_window == 480
    assert t.w_max == 0.4
    assert t.turnover_lambda == 0.25


def test_invalid_sizing_mode_rejected(tmp_path):
    with pytest.raises(ValueError):
        _daemon(tmp_path, FakeBroker(), sizing_mode="bogus")


def test_dynamic_risk_rebalance_records_risk_scale(tmp_path):
    # With the overlays on, a rebalance must still produce a consistent book and
    # surface the gross-exposure multiplier for observability.
    from live.heartbeat import read_heartbeat

    broker = FakeBroker()
    daemon = _daemon(
        tmp_path,
        broker,
        dynamic_risk=True,
        now_fn=lambda: datetime(2026, 5, 30, tzinfo=timezone.utc),
    )
    result = daemon.rebalance_once()

    assert result["reason"] == ""
    # last_risk_scale is a finite, positive multiplier set by the sizing pipeline.
    scale = daemon.trader.last_risk_scale
    assert np.isfinite(scale) and scale > 0
    # The persisted book equals the trader's full target book (no drift).
    expected = daemon.trader.target_book(_data_provider(), daemon.risk.equity)
    assert daemon.book.positions == pytest.approx(expected)
    # Heartbeat carries the sizing context.
    hb = read_heartbeat(tmp_path / "hb.json")
    assert hb["sizing_mode"] == "equal"
    assert hb["dynamic_risk"] is True
    assert hb["risk_scale"] == pytest.approx(scale, rel=1e-3)


# ── continuous liveness while sleeping between daily rebalances ──────────────


def test_daemon_beats_every_poll_chunk_while_sleeping(tmp_path):
    # The daemon can sleep for hours between rebalances; it must refresh the
    # heartbeat on every poll chunk so a monitor can tell a sleeping daemon
    # (fresh beat) from a dead/hung one (stale beat) — not beat once and go dark.
    broker = FakeBroker()
    now = datetime(2026, 5, 30, 8, 0, tzinfo=timezone.utc)
    daemon = _daemon(
        tmp_path,
        broker,
        data_provider=_exploding_provider,  # must not fire a rebalance
        rebalance_hour_utc=12,  # ~4h ahead → a long wait
        now_fn=lambda: now,
        poll_seconds=30,
    )

    beats: list[dict] = []
    real_heartbeat = daemon._heartbeat

    def spy(**extra):
        beats.append(extra)
        if len(beats) >= 3:
            daemon.request_stop()
        return real_heartbeat(**extra)

    daemon._heartbeat = spy
    daemon._sleep = lambda _s: None  # fast-forward the chunked sleep
    daemon.run()

    assert len(beats) >= 3, "expected a heartbeat on each poll chunk during the wait"
    assert all(b.get("sleeping") for b in beats)
    # wait_seconds counts down across chunks → a continuous, advancing signal.
    waits = [b["wait_seconds"] for b in beats]
    assert waits == sorted(waits, reverse=True)
    assert waits[0] > waits[-1]
    assert daemon.book.last_rebalance is None  # never rebalanced (slept only)


# ── equity-read resilience ──────────────────────────────────────────────────


def test_read_equity_swallows_broker_error(tmp_path):
    # A broker whose equity endpoint raises must not crash construction or the
    # breaker check; _read_equity degrades to 0.0 and the daemon falls back to
    # the 10k seed equity rather than dying.
    daemon = _daemon(tmp_path, RaisingEquityBroker())
    assert daemon._read_equity() == 0.0
    assert daemon.risk.equity == 10_000.0  # construction used the default seed


def test_breaker_check_tolerates_equity_outage(tmp_path):
    # When equity can't be read mid-run, breaker_check must skip the equity
    # update (not feed 0.0 into the RiskManager and trip a phantom drawdown) and
    # still answer from the existing breaker state.
    daemon = _daemon(tmp_path, RaisingEquityBroker())
    before = daemon.risk.equity
    ok, _ = daemon.breaker_check()
    assert ok is True
    assert daemon.risk.equity == before  # untouched by the failed read


# ── flatten edge cases (must never blind-trade on bad state) ─────────────────


def test_flatten_skips_symbol_with_unknown_exchange_state(tmp_path):
    # If the exchange state can't be read during a flatten, we must NOT issue a
    # close (we don't know the size/side) and must leave the persisted book
    # intact rather than wrongly zeroing it.
    save_book(TsmomBook(positions={EX_SYMBOL: 4.0}), tmp_path / "tsmom_state.json")
    broker = UnknownBroker()
    daemon = _daemon(tmp_path, broker, execute=True, data_provider=_exploding_provider)
    (tmp_path / "tsmom.kill").write_text("stop")

    result = daemon.rebalance_once()

    assert "kill-switch" in result["reason"]
    assert broker.closes == []  # couldn't read state → no blind close
    assert daemon.book.positions[EX_SYMBOL] == 4.0  # left intact, not zeroed


def test_flatten_keeps_book_when_close_order_fails(tmp_path):
    # A close order rejected by the exchange must leave the book reflecting the
    # still-open position (not optimistically zeroed) so the next cycle retries.
    save_book(TsmomBook(positions={EX_SYMBOL: 4.0}), tmp_path / "tsmom_state.json")
    broker = FailCloseBroker(positions={EX_SYMBOL: {"contracts": 4.0, "side": "long"}})
    daemon = _daemon(tmp_path, broker, execute=True, data_provider=_exploding_provider)
    (tmp_path / "tsmom.kill").write_text("stop")

    result = daemon.rebalance_once()

    assert "kill-switch" in result["reason"]
    assert broker.closes == [(EX_SYMBOL, "long", 4.0)]  # close was attempted
    assert daemon.book.positions[EX_SYMBOL] == 4.0  # failed → book NOT zeroed


def test_flatten_dry_run_zeroes_book_without_ordering(tmp_path):
    # In dry-run (execute=False) a flatten must zero the local book for planning
    # but never touch the exchange.
    save_book(TsmomBook(positions={EX_SYMBOL: 4.0}), tmp_path / "tsmom_state.json")
    broker = FakeBroker(positions={EX_SYMBOL: {"contracts": 4.0, "side": "long"}})
    daemon = _daemon(tmp_path, broker, execute=False, data_provider=_exploding_provider)
    (tmp_path / "tsmom.kill").write_text("stop")

    daemon.rebalance_once()

    assert broker.closes == []  # dry run never closes live
    assert daemon.book.positions[EX_SYMBOL] == 0.0  # but the plan is flat


# ── data-provider failure: skip the window, hold the book ────────────────────


def test_data_provider_failure_skips_window_without_flatten(tmp_path):
    # Stale/missing data is transient: skip the window and HOLD the existing
    # book. Crucially it must not flatten (that would churn on every feed blip)
    # and must not consume the day (last_rebalance stays unset so it retries).
    broker = FakeBroker(positions={EX_SYMBOL: {"contracts": 2.0, "side": "long"}})
    notes: list = []

    def boom():
        raise RuntimeError("stale feed")

    daemon = _daemon(
        tmp_path,
        broker,
        execute=True,
        data_provider=boom,
        notify=lambda *a, **k: notes.append((a, k)),
        now_fn=lambda: datetime(2026, 5, 30, tzinfo=timezone.utc),
    )

    result = daemon.rebalance_once()

    assert result["executed"] is False
    assert "data unavailable" in result["reason"]
    assert broker.closes == []  # NOT flattened on a data blip
    assert broker.market_orders == []
    assert daemon.book.last_rebalance is None  # window not consumed → will retry
    assert any(kw.get("level") == "warning" for _, kw in notes)


# ── pre-trade gate ───────────────────────────────────────────────────────────


def test_pre_trade_check_veto_holds_book(tmp_path):
    # A vetoed gate consumes the day (so we don't re-fire all day) but holds the
    # existing book and issues no orders — distinct from a breaker flatten.
    save_book(TsmomBook(positions={EX_SYMBOL: 2.0}), tmp_path / "tsmom_state.json")
    broker = FakeBroker(positions={EX_SYMBOL: {"contracts": 2.0, "side": "long"}})
    notes: list = []
    daemon = _daemon(
        tmp_path,
        broker,
        execute=True,
        pre_trade_check=lambda data: (False, "deploy gate red"),
        notify=lambda *a, **k: notes.append((a, k)),
        now_fn=lambda: datetime(2026, 5, 30, tzinfo=timezone.utc),
    )

    result = daemon.rebalance_once()

    assert result["executed"] is False
    assert "vetoed" in result["reason"] and "deploy gate red" in result["reason"]
    assert broker.market_orders == [] and broker.closes == []
    assert daemon.book.positions[EX_SYMBOL] == 2.0  # held, not flattened
    assert daemon.book.last_rebalance == "2026-05-30"  # day consumed


def test_pre_trade_check_pass_allows_rebalance(tmp_path):
    # A passing gate must be called with the fetched data and let the rebalance
    # proceed to produce orders.
    broker = FakeBroker()
    seen: dict = {}

    def gate(data):
        seen["data"] = data
        return True, "clear"

    daemon = _daemon(
        tmp_path,
        broker,
        pre_trade_check=gate,
        now_fn=lambda: datetime(2026, 5, 30, tzinfo=timezone.utc),
    )

    result = daemon.rebalance_once()

    assert SYMBOL in seen["data"]  # gate saw the live data
    assert result["reason"] == ""
    assert result["orders"], "trending market from flat should produce an entry"


# ── run-loop fault tolerance ─────────────────────────────────────────────────


def test_run_loop_recovers_from_rebalance_error(tmp_path):
    # A rebalance that raises must be caught, alerted at critical, and backed off
    # — never allowed to kill the daemon.
    broker = FakeBroker()
    now = datetime(2026, 5, 30, 12, 0, tzinfo=timezone.utc)
    daemon = _daemon(tmp_path, broker, rebalance_hour_utc=12, now_fn=lambda: now)

    notes: list = []
    daemon.notify = lambda *a, **k: notes.append((a, k))
    calls = {"n": 0}

    def boom():
        calls["n"] += 1
        raise RuntimeError("kaboom")

    daemon.rebalance_once = boom
    # The error-path backoff sleep stops the loop after the first failure.
    daemon._sleep = lambda _s: daemon.request_stop()
    daemon.run()

    assert calls["n"] == 1  # error didn't escape the loop
    assert any(kw.get("level") == "critical" for _, kw in notes)


def test_run_loop_recovers_from_monitoring_path_error(tmp_path):
    # An error in the sleep/heartbeat/intraday path (not the rebalance) must also
    # be caught, alerted at critical, and backed off. The long-running loop has to
    # survive ANY single-iteration fault, not just a rebalance failure — a
    # heartbeat-write error or a flatten that raises must never end supervision.
    broker = FakeBroker()
    now = datetime(2026, 5, 30, 8, 0, tzinfo=timezone.utc)  # window in the future
    daemon = _daemon(tmp_path, broker, rebalance_hour_utc=12, now_fn=lambda: now)

    notes: list = []
    daemon.notify = lambda *a, **k: notes.append((a, k))
    calls = {"n": 0}

    def boom(*a, **k):
        calls["n"] += 1
        raise RuntimeError("heartbeat disk full")

    daemon._heartbeat = boom  # first heartbeat in the sleep loop raises
    # The outer-guard backoff sleep stops the loop after the first failure.
    daemon._sleep = lambda _s: daemon.request_stop()
    daemon.run()

    assert calls["n"] == 1  # monitoring-path error didn't escape the loop
    assert any(kw.get("level") == "critical" for _, kw in notes)


# ── signal wiring ────────────────────────────────────────────────────────────


def test_install_signals_wires_request_stop(tmp_path, monkeypatch):
    # With install_signals=True, SIGTERM/SIGINT must be wired to request_stop so
    # an orchestrator (systemd/k8s) can ask for a graceful drain. We stub the
    # signal module so the test never mutates the real process handlers.
    import live.tsmom_daemon as mod

    captured: dict = {}

    def fake_signal(sig, handler):
        captured[sig] = handler

    monkeypatch.setattr(mod._signal, "signal", fake_signal)
    daemon = _daemon(tmp_path, FakeBroker(), install_signals=True)

    assert mod._signal.SIGTERM in captured
    assert mod._signal.SIGINT in captured

    daemon._running = True
    captured[mod._signal.SIGTERM]()  # simulate delivery
    assert daemon._running is False


def test_install_signals_tolerates_non_main_thread(tmp_path, monkeypatch):
    # signal.signal raises ValueError off the main thread (e.g. a worker/pytest
    # thread). The daemon must swallow that and construct anyway rather than
    # refusing to start.
    import live.tsmom_daemon as mod

    def raising_signal(sig, handler):
        raise ValueError("signal only works in main thread")

    monkeypatch.setattr(mod._signal, "signal", raising_signal)
    daemon = _daemon(tmp_path, FakeBroker(), install_signals=True)
    assert daemon is not None  # construction survived the ValueError


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
