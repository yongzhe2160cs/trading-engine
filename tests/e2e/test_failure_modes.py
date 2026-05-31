"""
E2E #6 — Failure modes.

The pipeline must fail *loudly and safely*, never silently:

  * a broker that drops mid-trade surfaces the error and leaves state
    uncorrupted, and the daemon recovers cleanly on the next cycle once the
    connection is back;
  * an unknown/unreadable exchange position state is refused rather than traded
    on (no guessing a flat book);
  * corrupted OHLCV (missing columns, all-garbage rows) is rejected by the
    loader with a clear error;
  * a data feed that raises is caught by the daemon — it skips the window,
    records the reason, and keeps running.
"""

from __future__ import annotations

import pandas as pd
import pytest

from data.csv_loader import load_ohlcv_csv
from live.tsmom_daemon import TsmomDaemon
from live.tsmom_trader import TsmomTrader
from strategy.tsmom import TsmomParams
from tests.e2e.synth import (
    FakeBroker,
    FlakyBroker,
    UnknownStateBroker,
    make_ohlcv,
)

SYMBOL = "BTC_USDT_USDT"
EX_SYMBOL = "BTC/USDT:USDT"


def _params():
    return TsmomParams(lookback=48, vol_window=48, target_vol=0.20, max_leverage=1.0, rebalance=24)


def _data_provider():
    return {SYMBOL: make_ohlcv(800, trend=0.0008, vol=0.004, seed=3)}


def _daemon(tmp_path, broker, data_provider):
    from datetime import datetime, timezone

    notifies: list = []
    daemon = TsmomDaemon(
        broker,
        data_provider=data_provider,
        symbols=[SYMBOL],
        params=_params(),
        execute=True,
        state_path=tmp_path / "state.json",
        kill_switch_path=tmp_path / "k.kill",
        heartbeat_path=tmp_path / "hb.json",
        notify=lambda msg, level="info", **kw: notifies.append((level, msg)),
        now_fn=lambda: datetime(2025, 4, 1, tzinfo=timezone.utc),
        install_signals=False,
    )
    return daemon, notifies


# ── broker dies mid-trade, then recovers ────────────────────────────────────


def test_broker_failure_mid_trade_is_surfaced_and_recovers(tmp_path):
    broker = FlakyBroker(10_000.0, down=True)
    daemon, _ = _daemon(tmp_path, broker, _data_provider)

    # Connection is down: the rebalance must raise, not silently no-op.
    with pytest.raises(ConnectionError):
        daemon.rebalance_once()
    # State uncorrupted — no phantom position recorded from the failed attempt.
    assert daemon.book.positions.get(EX_SYMBOL, 0.0) == 0.0
    assert broker.closes == []

    # Connection restored → next cycle completes and opens the book.
    broker.down = False
    result = daemon.rebalance_once()
    assert result["executed"] is True
    assert len(broker.market_orders) >= 1
    assert abs(daemon.book.positions.get(EX_SYMBOL, 0.0)) > 0


def test_run_loop_swallows_rebalance_error_and_keeps_beating(tmp_path):
    """The supervised loop must not die on a transient broker error: it alerts
    critical and the daemon stays alive (mirrors TsmomDaemon.run's try/except)."""
    broker = FlakyBroker(10_000.0, down=True)
    daemon, notifies = _daemon(tmp_path, broker, _data_provider)

    # Emulate one supervised iteration of run()'s body.
    try:
        daemon.rebalance_once()
    except Exception as e:  # exactly what run() catches
        daemon.notify(f"TSMOM rebalance error: {e}", level="critical")
    critical = [m for lvl, m in notifies if lvl == "critical"]
    assert critical and "rebalance error" in critical[0]
    # daemon object is still usable afterwards
    broker.down = False
    assert daemon.rebalance_once()["executed"] is True


# ── unknown exchange state is refused ───────────────────────────────────────


def test_unknown_position_state_is_refused_not_traded(tmp_path):
    """If the exchange can't tell us the position, the trader must raise rather
    than assume flat and place a (possibly doubling-up) order."""
    trader = TsmomTrader(UnknownStateBroker(10_000.0), execute=True, params=_params())
    data = {SYMBOL: make_ohlcv(800, trend=0.0008, vol=0.004, seed=3)}
    with pytest.raises(RuntimeError, match="unavailable"):
        trader.plan(data, 10_000.0)


# ── corrupted data is rejected by the loader ────────────────────────────────


def test_loader_rejects_missing_columns(tmp_path):
    bad = tmp_path / "bad.csv"
    # Has a timestamp but no OHLCV columns.
    pd.DataFrame(
        {"timestamp": pd.date_range("2024-01-01", periods=10, freq="1h"), "price": range(10)}
    ).to_csv(bad, index=False)
    with pytest.raises(ValueError, match="missing required column"):
        load_ohlcv_csv(bad)


def test_loader_rejects_all_garbage_rows(tmp_path):
    bad = tmp_path / "garbage.csv"
    n = 10
    pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", periods=n, freq="1h"),
            "open": ["x"] * n,
            "high": ["x"] * n,
            "low": ["x"] * n,
            "close": ["x"] * n,
            "volume": ["x"] * n,
        }
    ).to_csv(bad, index=False)
    with pytest.raises(ValueError, match="no valid OHLCV rows"):
        load_ohlcv_csv(bad)


def test_loader_rejects_missing_timestamp(tmp_path):
    bad = tmp_path / "nots.csv"
    pd.DataFrame(
        {"open": [1, 2], "high": [1, 2], "low": [1, 2], "close": [1, 2], "volume": [1, 2]}
    ).to_csv(bad, index=False)
    with pytest.raises(ValueError, match="[Nn]o timestamp"):
        load_ohlcv_csv(bad)


# ── data feed raising is handled gracefully by the daemon ───────────────────


def test_daemon_survives_data_outage(tmp_path):
    """A data_provider that raises must not crash the daemon: the window is
    skipped, the reason recorded, no orders placed, and the heartbeat updated."""

    def exploding_provider():
        raise RuntimeError("data feed stale")

    broker = FakeBroker(10_000.0)
    daemon, notifies = _daemon(tmp_path, broker, exploding_provider)

    result = daemon.rebalance_once()
    assert result["executed"] is False
    assert "data unavailable" in result["reason"]
    assert broker.market_orders == []  # nothing traded on bad data
    assert (tmp_path / "hb.json").exists()  # still beating
    warnings = [m for lvl, m in notifies if lvl == "warning"]
    assert any("data unavailable" in m for m in warnings)
