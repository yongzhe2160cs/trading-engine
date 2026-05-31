"""
Parity tests for live/trader.py using a mock broker (no ccxt / network).

Verifies the live entry path matches the backtest engine on the things that
affect real-money sizing — notably ADX-strength position scaling, which the
live trader previously failed to apply.
"""
import numpy as np
import pandas as pd
import pytest

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from config.settings import StrategyParams, RiskParams
from strategy.indicators import add_indicators
from strategy.signals import generate_signals
from data.synthetic import make_gbm_series
import live.trader as lt
from live.trader import LiveTrader
from execution.broker import PositionQuery, PositionStatus
from risk.manager import RiskManager

P = StrategyParams(adx_filter=False)


class MockBroker:
    """Minimal stand-in for execution.broker.Broker."""
    def __init__(self, equity=10_000.0):
        self._equity = equity
        self.orders = []
        self.closed = []
        self.sl_updates = []

    def get_equity(self):          return self._equity
    def get_position(self, sym):   return None          # always flat
    def place_order(self, **kw):
        self.orders.append(kw)
        return {"id": f"MOCK-{len(self.orders)}", **kw}
    def close_position(self, sym, side, size):
        self.closed.append((sym, side, size)); return {"id": "C"}
    def update_stop_loss(self, sym, sl):
        self.sl_updates.append((sym, sl)); return True


class UnknownPositionBroker(MockBroker):
    def get_position(self, sym):
        raise RuntimeError("temporary exchange outage")


class PartiallyFilledBroker(MockBroker):
    def __init__(self, cancel_succeeds):
        super().__init__()
        self.cancel_succeeds = cancel_succeeds
        self.cancel_attempts = []

    def get_position_state(self, sym):
        return PositionQuery(PositionStatus.OPEN, {
            "contracts": 0.5, "side": "long", "entryPrice": 101.0,
        })

    def fetch_order(self, order_id, sym):
        return {"id": order_id, "status": "open", "filled": 0.5}

    def cancel_order(self, order_id, sym):
        self.cancel_attempts.append((order_id, sym))
        return self.cancel_succeeds


def _find_long_signal_slice(seed=44, days=200):
    """Return (raw_slice, signal_ts) such that the slice's last CLOSED bar
    (iloc[-2] after re-indicatoring) carries a long entry signal."""
    raw  = make_gbm_series(days=days, seed=seed)
    proc = generate_signals(add_indicators(raw, P), P)
    cand = proc[(proc["signal"] == 1) & proc["sl_price"].notna() & proc["tp_price"].notna()]
    assert len(cand) > 0, "no long signals generated for test"
    ts  = cand.index[len(cand) // 2]           # a mid-series signal (well past warmup)
    loc = raw.index.get_loc(ts)
    return raw.iloc[: loc + 2], ts             # ts at position -2, next bar at -1


def _proc_frame(raw_slice):
    """Reproduce _process_symbol's joined frame: indicators + signal columns."""
    df  = add_indicators(raw_slice, P)
    sig = generate_signals(df, P)
    return df.join(sig[["signal", "sl_price", "tp_price"]], how="inner")


@pytest.fixture
def trader(monkeypatch):
    from live.state import clear_state
    clear_state()                              # isolate from any prior state file
    monkeypatch.setattr(lt, "STRATEGY", P)     # use adx-off params in the live path
    return LiveTrader(symbols=["BTC/USDT:USDT"], broker=MockBroker())


class TestLiveEntrySizing:
    def test_places_order_on_signal(self, trader, monkeypatch):
        raw_slice, _ = _find_long_signal_slice()
        monkeypatch.setattr(lt, "fetch_ohlcv", lambda *a, **k: raw_slice)
        trader._process_symbol("BTC/USDT:USDT")
        assert len(trader.broker.orders) == 1
        assert trader.broker.orders[0]["size"] > 0
        assert trader.broker.orders[0]["side"] == "buy"

    def test_size_includes_adx_scaling(self, trader, monkeypatch):
        """The order size must equal size_position WITH adx_value — i.e. the
        ADX-scaling parity fix is in effect."""
        raw_slice, _ = _find_long_signal_slice()
        monkeypatch.setattr(lt, "fetch_ohlcv", lambda *a, **k: raw_slice)

        proc = _proc_frame(raw_slice)
        last, cur = proc.iloc[-2], proc.iloc[-1]
        entry, sl = cur["open"], last["sl_price"]
        adx = float(last["adx"])

        rm = RiskManager(equity=10_000.0)
        expected = rm.size_position(entry, sl, symbol="BTC/USDT:USDT", adx_value=adx)

        trader._process_symbol("BTC/USDT:USDT")
        placed = trader.broker.orders[0]["size"]
        assert placed == pytest.approx(expected, rel=1e-6)

    def test_adx_scaling_actually_changes_size(self, monkeypatch):
        """Guard: when ADX > reference, the adx-aware size differs from the
        naive (no-adx) size — so the fix is observable, not a no-op."""
        rm = RiskManager(equity=10_000.0)
        # ADX well above the 25 reference → scaling should enlarge size
        base = rm.size_position(100.0, 98.0, symbol="BTC/USDT:USDT")
        scaled = rm.size_position(100.0, 98.0, symbol="BTC/USDT:USDT", adx_value=40.0)
        assert scaled > base


@pytest.mark.parametrize("equity", [0, float("nan"), float("inf"), "bad"])
def test_live_startup_halts_when_broker_equity_is_unavailable(monkeypatch, equity):
    from live.state import clear_state
    clear_state()
    monkeypatch.setattr(lt, "STRATEGY", P)
    trader = LiveTrader(symbols=["BTC/USDT:USDT"], broker=MockBroker(equity=equity))
    assert trader.risk._halted is True
    assert trader.risk.can_trade()[0] is False


def test_live_tick_halts_when_broker_equity_refresh_fails(trader, monkeypatch):
    trader.broker._equity = 0
    monkeypatch.setattr(trader, "_process_symbol", lambda symbol: None)
    trader._tick()
    assert trader.risk._halted is True
    assert trader._equity_read_alerted is True


class TestLiveCloseRecordsResult:
    def test_loss_increments_consec_counter(self, trader, monkeypatch):
        """When the exchange closes a losing position, the live trader must
        update the consecutive-loss counter (else that breaker is dead)."""
        from risk.manager import Position
        raw = make_gbm_series(days=60, seed=7)
        monkeypatch.setattr(lt, "fetch_ohlcv", lambda *a, **k: raw)
        proc = _proc_frame(raw)
        last_close = float(proc.iloc[-1]["close"])

        # Open a long entered ABOVE the current price → a loss on close
        trader.risk.open_positions["BTC/USDT:USDT"] = Position(
            symbol="BTC/USDT:USDT", side="long", entry=last_close * 1.1,
            sl=last_close * 1.0, tp=last_close * 1.3, size=0.01,
            sl_dist=last_close * 0.1, best_price=last_close * 1.1,
        )
        trader.broker = MockBroker()             # get_position → None (closed)
        assert trader.risk._consec_losses == 0
        trader._process_symbol("BTC/USDT:USDT")
        assert trader.risk._consec_losses == 1
        assert "BTC/USDT:USDT" not in trader.risk.open_positions
        # per-symbol daily PnL recorded (negative)
        assert trader.risk._symbol_daily_pnl["BTC/USDT:USDT"] < 0

    def test_unknown_exchange_state_preserves_position(self, trader, monkeypatch):
        from risk.manager import Position
        raw = make_gbm_series(days=60, seed=7)
        monkeypatch.setattr(lt, "fetch_ohlcv", lambda *a, **k: raw)
        trader.risk.open_positions["BTC/USDT:USDT"] = Position(
            symbol="BTC/USDT:USDT", side="long", entry=100, sl=90, tp=120,
            size=1, sl_dist=10, best_price=100,
        )
        trader.broker = UnknownPositionBroker()
        trader._process_symbol("BTC/USDT:USDT")
        assert "BTC/USDT:USDT" in trader.risk.open_positions

    def test_offline_close_counts_as_loss_and_requires_reconciliation(self, trader, monkeypatch):
        from risk.manager import Position
        symbol = "BTC/USDT:USDT"
        alerts = []
        monkeypatch.setattr(lt, "notify", lambda message, level: alerts.append((message, level)))
        trader.risk.open_positions[symbol] = Position(
            symbol=symbol, side="long", entry=100, sl=90, tp=120,
            size=1, sl_dist=10, best_price=100,
        )
        trader.pending_closes[symbol] = {"submitted_at": datetime.now(timezone.utc).isoformat()}
        trader._record_unknown_close(symbol, trader.risk.open_positions[symbol])
        assert symbol not in trader.risk.open_positions
        assert symbol not in trader.pending_closes
        assert trader.risk._consec_losses == 1
        assert alerts and alerts[0][1] == "critical"

    def test_stale_pending_close_halts_and_alerts_once(self, trader, monkeypatch):
        symbol = "BTC/USDT:USDT"
        alerts = []
        monkeypatch.setattr(lt, "PENDING_CLOSE_TTL_SEC", 1)
        monkeypatch.setattr(lt, "notify", lambda message, level: alerts.append((message, level)))
        trader.pending_closes[symbol] = {
            "submitted_at": (datetime.now(timezone.utc) - timedelta(seconds=2)).isoformat(),
        }
        assert trader._pending_close_active(symbol)
        assert trader.risk._halted is True
        assert len(alerts) == 1
        assert trader._pending_close_active(symbol)
        assert len(alerts) == 1

    def test_invalid_pending_close_timestamp_halts_and_alerts_once(self, trader, monkeypatch):
        symbol = "BTC/USDT:USDT"
        alerts = []
        monkeypatch.setattr(lt, "notify", lambda message, level: alerts.append((message, level)))
        trader.pending_closes[symbol] = {"submitted_at": "not-a-timestamp"}
        assert trader._pending_close_active(symbol)
        assert trader._pending_close_active(symbol)
        assert trader.risk._halted is True
        assert len(alerts) == 1


class TestPendingEntries:
    def test_accepted_order_is_pending_until_fill(self, trader, monkeypatch):
        raw_slice, _ = _find_long_signal_slice()
        monkeypatch.setattr(lt, "fetch_ohlcv", lambda *a, **k: raw_slice)
        trader._process_symbol("BTC/USDT:USDT")
        assert "BTC/USDT:USDT" in trader.pending_entries
        assert "BTC/USDT:USDT" not in trader.risk.open_positions

    def test_partial_fill_promotes_only_after_remainder_cancel(self, trader):
        symbol = "BTC/USDT:USDT"
        trader.broker = PartiallyFilledBroker(cancel_succeeds=True)
        trader.pending_entries[symbol] = {
            "order_id": "PARTIAL", "side": "long", "entry": 100.0,
            "sl": 90.0, "tp": 120.0, "size": 1.0,
            "submitted_at": datetime.now(timezone.utc).isoformat(),
        }
        trader._sync_pending_entries()
        assert trader.broker.cancel_attempts == [("PARTIAL", symbol)]
        assert symbol not in trader.pending_entries
        assert trader.risk.open_positions[symbol].size == pytest.approx(0.5)

    def test_partial_fill_cancel_failure_halts_and_preserves_pending(self, trader, monkeypatch):
        symbol = "BTC/USDT:USDT"
        alerts = []
        monkeypatch.setattr(lt, "notify", lambda message, level: alerts.append((message, level)))
        trader.broker = PartiallyFilledBroker(cancel_succeeds=False)
        trader.pending_entries[symbol] = {
            "order_id": "PARTIAL", "side": "long", "entry": 100.0,
            "sl": 90.0, "tp": 120.0, "size": 1.0,
            "submitted_at": datetime.now(timezone.utc).isoformat(),
        }
        trader._sync_pending_entries()
        trader._sync_pending_entries()
        assert trader.risk._halted is True
        assert symbol in trader.pending_entries
        assert symbol not in trader.risk.open_positions
        assert len(alerts) == 1

    def test_invalid_fill_details_halt_and_preserve_pending(self, trader, monkeypatch):
        symbol = "BTC/USDT:USDT"
        alerts = []
        monkeypatch.setattr(lt, "notify", lambda message, level: alerts.append((message, level)))
        broker = PartiallyFilledBroker(cancel_succeeds=True)
        broker.get_position_state = lambda sym: PositionQuery(PositionStatus.OPEN, {
            "contracts": float("nan"), "side": "long", "entryPrice": 101.0,
        })
        trader.broker = broker
        trader.pending_entries[symbol] = {
            "order_id": "PARTIAL", "side": "long", "entry": 100.0,
            "sl": 90.0, "tp": 120.0, "size": 1.0,
            "submitted_at": datetime.now(timezone.utc).isoformat(),
        }
        trader._sync_pending_entries()
        trader._sync_pending_entries()
        assert trader.risk._halted is True
        assert symbol in trader.pending_entries
        assert symbol not in trader.risk.open_positions
        assert len(alerts) == 1

    def test_invalid_pending_entry_timestamp_halts_and_preserves_pending(self, trader, monkeypatch):
        symbol = "BTC/USDT:USDT"
        alerts = []
        monkeypatch.setattr(lt, "notify", lambda message, level: alerts.append((message, level)))
        trader.pending_entries[symbol] = {
            "order_id": "PENDING", "side": "long", "entry": 100.0,
            "sl": 90.0, "tp": 120.0, "size": 1.0, "submitted_at": "not-a-timestamp",
        }
        trader._sync_pending_entries()
        trader._sync_pending_entries()
        assert trader.risk._halted is True
        assert symbol in trader.pending_entries
        assert len(alerts) == 1

    def test_filled_entry_without_visible_position_preserves_pending(self, trader, monkeypatch):
        symbol = "BTC/USDT:USDT"
        alerts = []
        monkeypatch.setattr(lt, "notify", lambda message, level: alerts.append((message, level)))
        trader.broker.fetch_order = lambda order_id, sym: {"status": "filled"}
        trader.pending_entries[symbol] = {
            "order_id": "FILLED", "side": "long", "entry": 100.0,
            "sl": 90.0, "tp": 120.0, "size": 1.0,
            "submitted_at": datetime.now(timezone.utc).isoformat(),
        }
        trader._sync_pending_entries()
        trader._sync_pending_entries()
        assert trader.risk._halted is True
        assert symbol in trader.pending_entries
        assert symbol not in trader.risk.open_positions
        assert len(alerts) == 1

    def test_stale_entry_cancel_request_preserves_pending_until_confirmed(self, trader, monkeypatch):
        symbol = "BTC/USDT:USDT"
        cancel_attempts = []
        monkeypatch.setattr(lt, "ENTRY_ORDER_TTL_SEC", 1)
        trader.broker.fetch_order = lambda order_id, sym: {"status": "open"}
        trader.broker.cancel_order = lambda order_id, sym: cancel_attempts.append(
            (order_id, sym)) or True
        trader.pending_entries[symbol] = {
            "order_id": "STALE", "side": "long", "entry": 100.0,
            "sl": 90.0, "tp": 120.0, "size": 1.0,
            "submitted_at": (datetime.now(timezone.utc) - timedelta(seconds=2)).isoformat(),
        }
        trader._sync_pending_entries()
        trader._sync_pending_entries()
        assert cancel_attempts == [("STALE", symbol)]
        assert symbol in trader.pending_entries
        assert trader.pending_entries[symbol]["cancel_requested_at"]

    def test_unresolved_entry_cancellation_halts_and_alerts_once(self, trader, monkeypatch):
        symbol = "BTC/USDT:USDT"
        alerts = []
        monkeypatch.setattr(lt, "ENTRY_ORDER_TTL_SEC", 1)
        monkeypatch.setattr(lt, "notify", lambda message, level: alerts.append((message, level)))
        trader.broker.fetch_order = lambda order_id, sym: {"status": "open"}
        stale = (datetime.now(timezone.utc) - timedelta(seconds=2)).isoformat()
        trader.pending_entries[symbol] = {
            "order_id": "STALE", "side": "long", "entry": 100.0,
            "sl": 90.0, "tp": 120.0, "size": 1.0,
            "submitted_at": stale, "cancel_requested_at": stale,
        }
        trader._sync_pending_entries()
        trader._sync_pending_entries()
        assert trader.risk._halted is True
        assert symbol in trader.pending_entries
        assert len(alerts) == 1


class TestLiveBlocksOnRisk:
    def test_no_order_when_flat_and_no_signal(self, trader, monkeypatch):
        # A flat, low-vol slice with no signal → no order
        raw = make_gbm_series(days=60, seed=99)
        monkeypatch.setattr(lt, "fetch_ohlcv", lambda *a, **k: raw)
        # Force the last closed bar to have no signal by using default (adx) params
        monkeypatch.setattr(lt, "STRATEGY", StrategyParams(adx_filter=True, adx_threshold=100))
        trader._process_symbol("BTC/USDT:USDT")
        assert len(trader.broker.orders) == 0

    def test_short_indicator_frame_is_skipped(self, trader, monkeypatch):
        idx = pd.date_range("2026-01-01", periods=1, freq="1h", tz="UTC")
        raw = pd.DataFrame({"close": [100.0]}, index=idx)
        sig = pd.DataFrame({"signal": [0], "sl_price": [np.nan], "tp_price": [np.nan]},
                           index=idx)
        monkeypatch.setattr(lt, "fetch_ohlcv", lambda *a, **k: raw)
        monkeypatch.setattr(lt, "add_indicators", lambda df, p: df)
        monkeypatch.setattr(lt, "generate_signals", lambda df, p: sig)
        trader._process_symbol("BTC/USDT:USDT")
        assert trader.broker.orders == []

    def test_state_save_failure_halts_and_alerts_once(self, trader, monkeypatch):
        alerts = []
        monkeypatch.setattr(lt, "save_state", lambda *args, **kwargs: False)
        monkeypatch.setattr(lt, "notify", lambda message, level: alerts.append((message, level)))
        trader._save_state()
        trader._save_state()
        assert trader.risk._halted is True
        assert len(alerts) == 1
        assert alerts[0][1] == "critical"

    def test_corrupt_snapshot_starts_halted(self, monkeypatch):
        alerts = []
        monkeypatch.setattr(lt, "load_snapshot", lambda: {
            "positions": {}, "risk": {}, "pending_entries": {}, "pending_closes": {},
            "load_error": "invalid json",
        })
        monkeypatch.setattr(lt, "notify", lambda message, level: alerts.append((message, level)))
        trader = LiveTrader(symbols=["BTC/USDT:USDT"], broker=MockBroker())
        assert trader.risk._halted is True
        assert alerts and alerts[0][1] == "critical"

    def test_invalid_risk_snapshot_starts_halted(self, monkeypatch):
        alerts = []
        monkeypatch.setattr(lt, "load_snapshot", lambda: {
            "positions": {}, "pending_entries": {}, "pending_closes": {},
            "risk": {"equity": 0, "peak_equity": 0, "daily_start": 0},
        })
        monkeypatch.setattr(lt, "notify", lambda message, level: alerts.append((message, level)))
        trader = LiveTrader(symbols=["BTC/USDT:USDT"], broker=MockBroker())
        assert trader.risk._halted is True
        assert alerts and alerts[0][1] == "critical"
