"""
E2E #11 — Daemon heartbeat → external health monitor.

The TSMOM daemon writes a heartbeat file; a separate ``TsmomDaemonMonitor``
process reads it to decide if the daemon is alive, halted, rebalancing, and in
sync with the exchange. This wires the two together: the daemon produces a
*real* heartbeat via ``rebalance_once``, and the monitor's checks run against
that file (with an explicit ``now_epoch`` so staleness is deterministic).
"""

from __future__ import annotations

from datetime import datetime, timezone

from live.heartbeat import read_heartbeat
from live.tsmom_daemon import TsmomDaemon
from live.tsmom_monitor import TsmomDaemonMonitor
from live.tsmom_state import TsmomBook, save_book
from config.settings import RiskParams
from risk.manager import RiskManager
from strategy.tsmom import TsmomParams
from tests.e2e.synth import FakeBroker, make_ohlcv

SYMBOL = "BTC_USDT_USDT"
EX_SYMBOL = "BTC/USDT:USDT"


def _params():
    return TsmomParams(lookback=48, vol_window=48, target_vol=0.20, max_leverage=1.0, rebalance=24)


def _run_daemon_once(tmp_path, broker, *, max_total_dd=0.99):
    risk = RiskManager(
        params=RiskParams(max_daily_loss=0.99, max_total_dd=max_total_dd, max_open_trades=99),
        equity=broker.get_equity(),
    )
    daemon = TsmomDaemon(
        broker,
        data_provider=lambda: {SYMBOL: make_ohlcv(800, trend=0.0008, vol=0.004, seed=2)},
        symbols=[SYMBOL],
        params=_params(),
        risk=risk,
        execute=True,
        state_path=tmp_path / "state.json",
        kill_switch_path=tmp_path / "k.kill",
        heartbeat_path=tmp_path / "hb.json",
        now_fn=lambda: datetime(2026, 5, 31, tzinfo=timezone.utc),
        install_signals=False,
    )
    daemon.rebalance_once()
    return daemon


def _monitor(tmp_path, broker=None):
    return TsmomDaemonMonitor(
        broker,
        heartbeat_path=tmp_path / "hb.json",
        state_path=tmp_path / "state.json",
        max_heartbeat_age=120.0,
        now_fn=lambda: datetime(2026, 5, 31, tzinfo=timezone.utc),
    )


def test_monitor_sees_a_fresh_healthy_daemon(tmp_path):
    broker = FakeBroker(10_000.0)
    _run_daemon_once(tmp_path, broker)
    hb = read_heartbeat(tmp_path / "hb.json")
    assert hb is not None
    epoch = hb["epoch"]

    mon = _monitor(tmp_path)
    alive = mon.check_alive(hb, now_epoch=epoch + 1)  # 1s old → fresh
    assert alive.ok, alive.detail
    assert mon.check_not_halted(hb).ok


def test_monitor_flags_a_stale_heartbeat(tmp_path):
    broker = FakeBroker(10_000.0)
    _run_daemon_once(tmp_path, broker)
    hb = read_heartbeat(tmp_path / "hb.json")
    epoch = hb["epoch"]

    mon = _monitor(tmp_path)
    # Far past the 120s limit → the daemon looks dead/hung.
    stale = mon.check_alive(hb, now_epoch=epoch + 10_000)
    assert stale.ok is False
    assert "old" in stale.detail.lower() or "limit" in stale.detail.lower()


def test_monitor_reports_no_heartbeat_as_dead(tmp_path):
    mon = _monitor(tmp_path)  # nothing written
    check = mon.check_alive(None, now_epoch=1_700_000_000.0)
    assert check.ok is False
    assert "no heartbeat" in check.detail.lower()


def test_monitor_flags_halted_daemon(tmp_path):
    """Crash equity past the drawdown limit so the daemon halts; the heartbeat
    must carry halted=True and the monitor must flag it."""
    broker = FakeBroker(10_000.0)
    daemon = _run_daemon_once(tmp_path, broker, max_total_dd=0.10)
    broker.set_equity(8_000.0)  # 20% drawdown > 10% limit
    daemon.rebalance_once()

    hb = read_heartbeat(tmp_path / "hb.json")
    assert hb["halted"] is True
    not_halted = _monitor(tmp_path).check_not_halted(hb)
    assert not_halted.ok is False
    assert "halted" in not_halted.detail.lower()


def test_monitor_detects_book_exchange_mismatch(tmp_path):
    """Persisted book says we hold 5 contracts; the exchange reports flat — the
    monitor's reconciliation check must fail."""
    save_book(
        TsmomBook(positions={EX_SYMBOL: 5.0}, risk=None, last_rebalance="2026-05-31"),
        tmp_path / "state.json",
    )
    broker = FakeBroker(10_000.0, positions={})  # exchange flat
    check = _monitor(tmp_path, broker=broker).check_book_matches()
    assert check.ok is False
    assert EX_SYMBOL in check.detail


def test_monitor_run_once_aggregates_health(tmp_path):
    """End-to-end: a healthy daemon's heartbeat makes the monitor's headline
    run_once() report healthy (book check skipped in heartbeat-only mode)."""
    broker = FakeBroker(10_000.0)
    _run_daemon_once(tmp_path, broker)
    healthy = _monitor(tmp_path).run_once()  # no broker → book check skipped
    assert healthy is True
