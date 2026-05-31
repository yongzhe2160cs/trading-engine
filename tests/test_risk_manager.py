"""
Tests for risk/manager.py — position sizing, circuit breakers, per-symbol limits.
"""

import pytest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

from risk.manager import RiskManager, Position
from config.settings import RiskParams


def _pos(symbol="BTC/USDT:USDT", side="long", entry=100.0, sl=98.0, tp=104.0, size=1.0):
    return Position(
        symbol=symbol,
        side=side,
        entry=entry,
        sl=sl,
        tp=tp,
        size=size,
        sl_dist=abs(entry - sl),
        best_price=entry,
        be_triggered=False,
    )


# ── size_position ──────────────────────────────────────────────────────────────


class TestSizePosition:
    def test_basic_sizing(self):
        rp = RiskParams(risk_per_trade=0.01)
        rm = RiskManager(params=rp, equity=10_000)
        # risk $100 / $200 stop = 0.5 contracts
        size = rm.size_position(entry=1000.0, sl=800.0)
        assert size == pytest.approx(0.5, rel=1e-3)

    def test_zero_stop_returns_zero(self):
        rm = RiskManager(equity=10_000)
        assert rm.size_position(entry=100.0, sl=100.0) == 0.0

    def test_size_scales_with_equity(self):
        rp = RiskParams(risk_per_trade=0.01)
        rm1 = RiskManager(params=rp, equity=10_000)
        rm2 = RiskManager(params=rp, equity=20_000)
        s1 = rm1.size_position(100.0, 98.0)
        s2 = rm2.size_position(100.0, 98.0)
        assert s2 == pytest.approx(s1 * 2, rel=1e-3)

    def test_size_scales_with_risk_pct(self):
        rm1 = RiskManager(params=RiskParams(risk_per_trade=0.01), equity=10_000)
        rm2 = RiskManager(params=RiskParams(risk_per_trade=0.02), equity=10_000)
        s1 = rm1.size_position(100.0, 98.0)
        s2 = rm2.size_position(100.0, 98.0)
        assert s2 == pytest.approx(s1 * 2, rel=1e-3)

    def test_correlation_discount_single_correlated(self):
        """One correlated position open → 50% discount."""
        rp = RiskParams(risk_per_trade=0.01, corr_discount=0.50)
        rm = RiskManager(params=rp, equity=10_000)
        rm.open_positions["ETH/USDT:USDT"] = _pos("ETH/USDT:USDT")

        full = rm.size_position(100.0, 98.0)
        disc = rm.size_position(100.0, 98.0, symbol="BTC/USDT:USDT")
        assert disc == pytest.approx(full * 0.5, rel=1e-2)

    def test_correlation_discount_two_correlated(self):
        """Two correlated positions open → at most 10% size floor."""
        rp = RiskParams(risk_per_trade=0.01, corr_discount=0.50)
        rm = RiskManager(params=rp, equity=10_000)
        rm.open_positions["ETH/USDT:USDT"] = _pos("ETH/USDT:USDT")
        rm.open_positions["SOL/USDT:USDT"] = _pos("SOL/USDT:USDT")

        full = rm.size_position(100.0, 98.0)
        disc = rm.size_position(100.0, 98.0, symbol="BTC/USDT:USDT")
        # 1 - 2*0.5 = 0 → floored at 0.1
        assert disc == pytest.approx(full * 0.10, rel=1e-2)

    def test_no_discount_for_uncorrelated_symbol(self):
        """Uncorrelated symbol (e.g. AAPL) should not trigger discount."""
        rp = RiskParams(risk_per_trade=0.01, corr_discount=0.50)
        rm = RiskManager(params=rp, equity=10_000)
        rm.open_positions["ETH/USDT:USDT"] = _pos("ETH/USDT:USDT")

        full = rm.size_position(100.0, 98.0)
        disc = rm.size_position(100.0, 98.0, symbol="AAPL/USD")
        assert disc == pytest.approx(full, rel=1e-2)


# ── can_trade ──────────────────────────────────────────────────────────────────


class TestCanTrade:
    def test_fresh_manager_allows_trade(self):
        rm = RiskManager(equity=10_000)
        ok, reason = rm.can_trade()
        assert ok
        assert reason == ""

    def test_blocks_after_daily_loss_limit(self):
        rp = RiskParams(max_daily_loss=0.03)
        rm = RiskManager(params=rp, equity=10_000)
        rm.update_equity(10_000)  # warm up _day so next call doesn't reset daily_start
        rm.update_equity(9_600)  # -4% → exceeds 3% limit
        ok, reason = rm.can_trade()
        assert not ok
        assert "daily" in reason

    def test_blocks_after_max_drawdown(self):
        rp = RiskParams(max_total_dd=0.10)
        rm = RiskManager(params=rp, equity=10_000)
        rm.update_equity(8_900)  # -11% drawdown
        ok, reason = rm.can_trade()
        assert not ok
        assert "drawdown" in reason

    def test_blocks_on_max_open_trades(self):
        rp = RiskParams(max_open_trades=2)
        rm = RiskManager(params=rp, equity=10_000)
        rm.open_positions["BTC"] = _pos("BTC")
        rm.open_positions["ETH"] = _pos("ETH")
        ok, reason = rm.can_trade()
        assert not ok
        assert "open trades" in reason

    def test_allows_up_to_max_open_trades(self):
        rp = RiskParams(max_open_trades=3)
        rm = RiskManager(params=rp, equity=10_000)
        rm.open_positions["BTC"] = _pos("BTC")
        rm.open_positions["ETH"] = _pos("ETH")
        ok, _ = rm.can_trade()
        assert ok

    def test_symbol_daily_loss_blocks_that_symbol(self):
        rp = RiskParams(max_symbol_daily_loss=0.02)
        rm = RiskManager(params=rp, equity=10_000)
        # Record $250 loss for BTC (= 2.5% of $10k equity → over the 2% limit)
        rm.record_trade_pnl("BTC/USDT:USDT", -250.0)
        ok, reason = rm.can_trade(symbol="BTC/USDT:USDT")
        assert not ok
        assert "BTC/USDT:USDT" in reason

    def test_symbol_daily_loss_does_not_block_other_symbol(self):
        rp = RiskParams(max_symbol_daily_loss=0.02)
        rm = RiskManager(params=rp, equity=10_000)
        rm.record_trade_pnl("BTC/USDT:USDT", -250.0)
        ok, _ = rm.can_trade(symbol="ETH/USDT:USDT")
        assert ok

    def test_halted_blocks_all_trades(self):
        rm = RiskManager(equity=10_000)
        rm._halted = True
        ok, reason = rm.can_trade()
        assert not ok
        assert "halt" in reason

    def test_resume_clears_halt(self):
        rm = RiskManager(equity=10_000)
        rm._halted = True
        rm.resume()
        ok, _ = rm.can_trade()
        assert ok


# ── update_equity / daily stats ────────────────────────────────────────────────


class TestUpdateEquity:
    def test_peak_equity_tracks_maximum(self):
        rm = RiskManager(equity=10_000)
        rm.update_equity(12_000)
        rm.update_equity(11_000)
        assert rm._peak_equity == 12_000

    def test_drawdown_property(self):
        rm = RiskManager(equity=10_000)
        rm.update_equity(9_000)
        assert rm.drawdown == pytest.approx(0.10, rel=1e-3)

    def test_daily_pnl_pct_property(self):
        rm = RiskManager(equity=10_000)
        rm.update_equity(10_000)  # warm up _day
        rm.update_equity(10_500)
        assert rm.daily_pnl_pct == pytest.approx(0.05, rel=1e-3)

    def test_daily_start_resets_on_new_day(self):
        rm = RiskManager(equity=10_000)
        rm.update_equity(9_500)
        # Simulate next calendar day
        with patch("risk.manager.datetime") as mock_dt:
            mock_dt.now.return_value = datetime.now(timezone.utc) + timedelta(days=1)
            rm.update_equity(9_600)
        assert rm._daily_start == 9_600

    def test_symbol_daily_pnl_resets_on_new_day(self):
        rp = RiskParams(max_symbol_daily_loss=0.02)
        rm = RiskManager(params=rp, equity=10_000)
        rm.record_trade_pnl("BTC/USDT:USDT", -300.0)
        # Simulate day rollover
        with patch("risk.manager.datetime") as mock_dt:
            mock_dt.now.return_value = datetime.now(timezone.utc) + timedelta(days=1)
            rm.update_equity(9_700)
        # Per-symbol P&L should have been cleared
        ok, _ = rm.can_trade(symbol="BTC/USDT:USDT")
        assert ok

    def test_daily_boundary_uses_utc_not_local(self):
        """The daily reset must key off the UTC calendar date, not the host's
        local date. The alerter's daily summary, Bybit funding settlement, and
        the daemon's rebalance hour are all UTC; a local-time boundary here
        would misalign the daily-loss breaker window on any non-UTC host.
        Regression for issue #153."""
        rm = RiskManager(equity=10_000)
        with patch("risk.manager.datetime") as mock_dt:
            # Late on a UTC day
            mock_dt.now.return_value = datetime(2026, 1, 1, 23, 0, tzinfo=timezone.utc)
            rm.update_equity(10_000)
            rm.update_equity(9_500)
            assert rm._daily_start == 10_000  # same UTC day → no reset

            # Just past UTC midnight → new UTC day
            mock_dt.now.return_value = datetime(2026, 1, 2, 1, 0, tzinfo=timezone.utc)
            rm.update_equity(9_400)
            assert rm._daily_start == 9_400  # rolled to the new UTC day

        # The boundary must have been computed from UTC, never from local time.
        mock_dt.now.assert_called_with(timezone.utc)


# ── check_rrr ─────────────────────────────────────────────────────────────────


class TestCheckRRR:
    def test_accepts_good_rrr(self):
        rm = RiskManager()
        assert rm.check_rrr(entry=100, sl=98, tp=103, side="long")  # RRR = 1.5

    def test_rejects_bad_rrr(self):
        rm = RiskManager()
        assert not rm.check_rrr(entry=100, sl=98, tp=101, side="long")  # RRR = 0.5

    def test_rejects_zero_risk(self):
        rm = RiskManager()
        assert not rm.check_rrr(entry=100, sl=100, tp=103, side="long")


# ── ADX-strength sizing ──────────────────────────────────────────────────────


class TestAdxScaling:
    def test_adx_scales_size_proportionally(self):
        rp = RiskParams(
            risk_per_trade=0.01, adx_size_scale=True, adx_threshold_ref=25.0, adx_size_scale_max=1.5
        )
        rm = RiskManager(params=rp, equity=10_000)
        base = rm.size_position(100.0, 98.0)  # adx_value=None → no scaling
        scaled = rm.size_position(100.0, 98.0, adx_value=30.0)  # 30/25 = 1.2×
        assert scaled == pytest.approx(base * 1.2, rel=1e-3)

    def test_adx_scaling_capped_at_max(self):
        rp = RiskParams(
            risk_per_trade=0.01, adx_size_scale=True, adx_threshold_ref=25.0, adx_size_scale_max=1.5
        )
        rm = RiskManager(params=rp, equity=10_000)
        base = rm.size_position(100.0, 98.0)
        scaled = rm.size_position(100.0, 98.0, adx_value=100.0)  # 4× raw → capped at 1.5×
        assert scaled == pytest.approx(base * 1.5, rel=1e-3)

    def test_adx_below_ref_leaves_size_unchanged(self):
        rp = RiskParams(risk_per_trade=0.01, adx_size_scale=True, adx_threshold_ref=25.0)
        rm = RiskManager(params=rp, equity=10_000)
        base = rm.size_position(100.0, 98.0)
        same = rm.size_position(100.0, 98.0, adx_value=20.0)  # below ref → no scaling
        assert same == pytest.approx(base, rel=1e-9)

    def test_disabled_adx_ignores_value(self):
        rp = RiskParams(risk_per_trade=0.01, adx_size_scale=False, adx_threshold_ref=25.0)
        rm = RiskManager(params=rp, equity=10_000)
        base = rm.size_position(100.0, 98.0)
        same = rm.size_position(100.0, 98.0, adx_value=100.0)  # flag off → ignored
        assert same == pytest.approx(base, rel=1e-9)


# ── risk-amount floor: overlays can drive size to flat ───────────────────────


class TestRiskAmountGuard:
    def test_flat_derisk_state_zeroes_size(self):
        # When the drawdown overlay says "flat", drawdown_scale() returns 0.0 →
        # risk_amount collapses to 0 and size_position must return exactly 0.0
        # (go flat) rather than a tiny floored positive size.
        rp = RiskParams(risk_per_trade=0.01, dd_scale_enable=True)
        rm = RiskManager(params=rp, equity=10_000)
        rm._derisk_state = "flat"
        assert rm.size_position(100.0, 98.0) == 0.0


# ── open-position registry ───────────────────────────────────────────────────


class TestPositionRegistry:
    def test_register_then_close_returns_position(self):
        rm = RiskManager(equity=10_000)
        pos = _pos("BTC/USDT:USDT")
        rm.register_position(pos)
        assert rm.open_positions["BTC/USDT:USDT"] is pos
        assert rm.close_position("BTC/USDT:USDT") is pos
        assert "BTC/USDT:USDT" not in rm.open_positions

    def test_close_absent_symbol_returns_none(self):
        rm = RiskManager(equity=10_000)
        assert rm.close_position("MISSING/USDT:USDT") is None


# ── crash-safe snapshot / restore ────────────────────────────────────────────


class TestSnapshotRoundTrip:
    def test_snapshot_restore_round_trip(self):
        rm = RiskManager(equity=10_000)
        rm.update_equity(12_000.0)  # establish a peak
        rm.update_equity(9_000.0)  # drop into drawdown
        rm._halted = True
        rm.record_trade_pnl("BTC/USDT:USDT", -50.0)
        rm.record_trade_result(-10.0)  # consec_losses → 1
        snap = rm.snapshot()

        fresh = RiskManager(equity=1.0)  # deliberately different seed
        fresh.restore_snapshot(snap)

        assert fresh.equity == rm.equity
        assert fresh._peak_equity == rm._peak_equity
        assert fresh._daily_start == rm._daily_start
        assert fresh._day == rm._day
        assert fresh._halted is True
        assert fresh._symbol_daily_pnl == {"BTC/USDT:USDT": -50.0}
        assert fresh._consec_losses == 1

    def test_restore_empty_or_none_is_noop(self):
        rm = RiskManager(equity=10_000)
        before = rm.snapshot()
        rm.restore_snapshot({})  # falsy → early return, no mutation
        rm.restore_snapshot(None)
        assert rm.snapshot() == before


# ── portfolio-heat guard ─────────────────────────────────────────────────────


class TestPortfolioHeatGuard:
    def test_non_positive_equity_returns_zero_heat(self):
        # Heat is open-risk / equity; with equity ≤ 0 we must short-circuit to
        # 0.0 rather than divide by zero.
        rm = RiskManager(equity=10_000)
        rm.register_position(_pos(size=1.0))
        rm.equity = 0.0
        assert rm.portfolio_heat == 0.0


# ── circuit-breaker degenerate-equity guard ──────────────────────────────────
#
# The daily-loss and max-drawdown breakers divide by the day-start / peak
# equity references. A corrupt restored snapshot or a zero-equity account can
# leave those at 0; an *unguarded* divide would raise ZeroDivisionError inside
# can_trade() — i.e. the circuit breaker, the thing that is supposed to protect
# live money, would crash instead of returning a verdict (fail open). These
# tests pin the fail-safe behaviour: no exception, breaker simply doesn't trip
# on the un-computable ratio.


class TestBreakerDegenerateEquityGuard:
    def test_can_trade_with_zero_daily_start_does_not_raise(self):
        rm = RiskManager(equity=10_000)
        rm._daily_start = 0.0  # e.g. restored from a corrupt snapshot
        ok, reason = rm.can_trade()  # must not raise ZeroDivisionError
        assert ok is True and reason == ""

    def test_can_trade_with_zero_peak_equity_does_not_raise(self):
        rm = RiskManager(equity=10_000)
        rm._peak_equity = 0.0
        ok, reason = rm.can_trade()
        assert ok is True and reason == ""

    def test_can_trade_with_zero_equity_does_not_raise(self):
        # Both references derive from equity; a fully zeroed account must still
        # yield a clean (computable) verdict rather than crash.
        rm = RiskManager(equity=0.0)
        ok, reason = rm.can_trade()
        assert isinstance(ok, bool)

    def test_drawdown_property_zero_peak_returns_zero(self):
        rm = RiskManager(equity=10_000)
        rm._peak_equity = 0.0
        assert rm.drawdown == 0.0

    def test_daily_pnl_pct_zero_daily_start_returns_zero(self):
        rm = RiskManager(equity=10_000)
        rm._daily_start = 0.0
        assert rm.daily_pnl_pct == 0.0

    def test_real_daily_loss_still_trips_after_guard(self):
        # Guard must not weaken a legitimate breaker: a real -5% day on a
        # positive day-start still halts (max_daily_loss default 3%).
        rp = RiskParams(max_daily_loss=0.03)
        rm = RiskManager(params=rp, equity=10_000)
        rm._daily_start = 10_000.0
        rm.equity = 9_500.0  # -5%
        ok, reason = rm.can_trade()
        assert ok is False and reason == "daily loss limit"
