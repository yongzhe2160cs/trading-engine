"""
E2E #4 — Paper trading smoke test.

Runs the live ``TsmomDaemon`` against an in-memory broker for 48 simulated hours
on a deterministic price feed, with an injected clock. Asserts the end-to-end
live behaviours the daemon is responsible for:

  * positions open (a market order is placed and the book holds a target),
  * the equity/PnL is tracked into the heartbeat,
  * the heartbeat file fires every cycle with the expected fields,
  * a drawdown breach trips the circuit breaker → flatten + critical alert,
  * positions close on flatten and the book is zeroed.

Nothing here touches the network or needs API keys; the clock is injected so 48
"hours" run in milliseconds.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

from config.settings import RiskParams
from live.tsmom_daemon import TsmomDaemon
from risk.manager import RiskManager
from strategy.tsmom import TsmomParams
from tests.e2e.synth import FakeBroker, make_ohlcv

SYMBOL = "BTC_USDT_USDT"
EX_SYMBOL = "BTC/USDT:USDT"


def _params():
    return TsmomParams(lookback=48, vol_window=48, target_vol=0.20, max_leverage=1.0, rebalance=24)


def _build_daemon(tmp_path, broker, notifies, *, max_total_dd=0.10):
    risk = RiskManager(
        params=RiskParams(max_daily_loss=0.99, max_total_dd=max_total_dd, max_open_trades=99),
        equity=broker.get_equity(),
    )
    clock = {"t": datetime(2025, 3, 1, tzinfo=timezone.utc)}

    def notify(msg, level="info", **kw):
        notifies.append((level, msg))

    daemon = TsmomDaemon(
        broker,
        data_provider=lambda: {
            SYMBOL: make_ohlcv(1200, start=100.0, trend=0.0008, vol=0.004, seed=5)
        },
        symbols=[SYMBOL],
        params=_params(),
        risk=risk,
        execute=True,
        state_path=tmp_path / "state.json",
        kill_switch_path=tmp_path / "tsmom.kill",
        heartbeat_path=tmp_path / "hb.json",
        notify=notify,
        now_fn=lambda: clock["t"],
        install_signals=False,
    )
    return daemon, clock


def test_paper_session_opens_tracks_and_heartbeats(tmp_path):
    broker = FakeBroker(10_000.0)
    notifies: list = []
    daemon, clock = _build_daemon(tmp_path, broker, notifies)
    hb_path = tmp_path / "hb.json"

    # ── 48 simulated hours ────────────────────────────────────────────────
    for _ in range(48):
        clock["t"] += timedelta(hours=1)
        daemon.rebalance_once()

    # positions opened: at least one market order, book holds a non-zero target
    assert len(broker.market_orders) >= 1
    assert abs(daemon.book.positions.get(EX_SYMBOL, 0.0)) > 0

    # heartbeat fires with PnL/equity tracking fields
    assert hb_path.exists()
    hb = json.loads(hb_path.read_text())
    for field in ("ts", "epoch", "equity", "drawdown", "halted", "open_symbols"):
        assert field in hb, f"heartbeat missing '{field}'"
    assert hb["equity"] == 10_000.0
    assert hb["halted"] is False


def test_drawdown_breaker_flattens_and_alerts(tmp_path):
    broker = FakeBroker(10_000.0)
    notifies: list = []
    daemon, clock = _build_daemon(tmp_path, broker, notifies)

    # Open the book over a few normal cycles.
    for _ in range(5):
        clock["t"] += timedelta(hours=1)
        daemon.rebalance_once()
    assert (
        abs(daemon.book.positions.get(EX_SYMBOL, 0.0)) > 0
    ), "expected an open position to flatten"

    # Crash equity 20% (> 10% limit) → next cycle must trip the breaker.
    broker.set_equity(8_000.0)
    clock["t"] += timedelta(hours=1)
    result = daemon.rebalance_once()

    assert result["executed"] is False
    assert "drawdown" in result["reason"]
    # position closed and book zeroed
    assert len(broker.closes) >= 1
    assert daemon.book.positions.get(EX_SYMBOL, 0.0) == 0.0
    # a CRITICAL alert fired naming the flatten
    critical = [m for lvl, m in notifies if lvl == "critical"]
    assert critical and any("flattened" in m.lower() for m in critical)

    # breaker latches: a subsequent cycle stays halted (no new orders)
    orders_before = len(broker.market_orders)
    clock["t"] += timedelta(hours=1)
    daemon.rebalance_once()
    assert len(broker.market_orders) == orders_before


def test_kill_switch_halts_trading(tmp_path):
    """An operator kill-switch file halts + flattens without needing a loss."""
    broker = FakeBroker(10_000.0)
    notifies: list = []
    daemon, clock = _build_daemon(tmp_path, broker, notifies)

    clock["t"] += timedelta(hours=1)
    daemon.rebalance_once()  # open the book

    (tmp_path / "tsmom.kill").write_text("halt")
    clock["t"] += timedelta(hours=1)
    result = daemon.rebalance_once()

    assert result["executed"] is False
    assert "kill-switch" in result["reason"]
    assert daemon.book.positions.get(EX_SYMBOL, 0.0) == 0.0
