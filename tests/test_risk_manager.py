"""
Tests for risk/manager.py — position sizing, circuit breakers, per-symbol limits.
"""
import pytest
from datetime import date, timedelta
from unittest.mock import patch

from risk.manager import RiskManager, Position
from config.settings import RiskParams


def _pos(symbol="BTC/USDT:USDT", side="long", entry=100.0, sl=98.0, tp=104.0, size=1.0):
    return Position(
        symbol=symbol, side=side, entry=entry, sl=sl, tp=tp, size=size,
        sl_dist=abs(entry - sl), best_price=entry, be_triggered=False,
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

    @pytest.mark.parametrize(
        ("entry", "sl", "adx"),
        [
            (float("nan"), 98.0, None),
            (100.0, float("inf"), None),
            (100.0, 98.0, float("nan")),
        ],
    )
    def test_invalid_numeric_inputs_return_zero(self, entry, sl, adx):
        assert RiskManager(equity=10_000).size_position(entry, sl, adx_value=adx) == 0.0


# ── can_trade ──────────────────────────────────────────────────────────────────

class TestCanTrade:
    def test_fresh_manager_allows_trade(self):
        rm = RiskManager(equity=10_000)
        ok, reason = rm.can_trade()
        assert ok
        assert reason == ""

    @pytest.mark.parametrize("equity", [0, -1, float("nan"), float("inf")])
    def test_invalid_initial_equity_starts_halted(self, equity):
        rm = RiskManager(equity=equity)
        assert rm.can_trade()[0] is False
        assert rm._halted is True

    def test_blocks_after_daily_loss_limit(self):
        rp = RiskParams(max_daily_loss=0.03)
        rm = RiskManager(params=rp, equity=10_000)
        rm.update_equity(10_000)  # warm up _day so next call doesn't reset daily_start
        rm.update_equity(9_600)   # -4% → exceeds 3% limit
        ok, reason = rm.can_trade()
        assert not ok
        assert "daily" in reason

    def test_blocks_after_max_drawdown(self):
        rp = RiskParams(max_total_dd=0.10)
        rm = RiskManager(params=rp, equity=10_000)
        rm.update_equity(8_900)   # -11% drawdown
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

    def test_invalid_realised_pnl_halts_without_poisoning_symbol_total(self):
        rm = RiskManager(equity=10_000)
        rm.record_trade_pnl("BTC/USDT:USDT", -10.0)
        rm.record_trade_pnl("BTC/USDT:USDT", float("nan"))
        assert rm._symbol_daily_pnl["BTC/USDT:USDT"] == -10.0
        assert rm.can_trade()[0] is False

    def test_invalid_trade_result_halts_without_mutating_streak(self):
        rm = RiskManager(equity=10_000)
        rm.record_trade_result(-10.0)
        rm.record_trade_result(float("nan"))
        assert rm._consec_losses == 1
        assert rm.can_trade()[0] is False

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
        rm.update_equity(10_000)   # warm up _day
        rm.update_equity(10_500)
        assert rm.daily_pnl_pct == pytest.approx(0.05, rel=1e-3)

    def test_daily_start_resets_on_new_day(self):
        rm = RiskManager(equity=10_000)
        rm.update_equity(9_500)
        # Simulate next calendar day
        with patch("risk.manager.date") as mock_date:
            mock_date.today.return_value = date.today() + timedelta(days=1)
            rm.update_equity(9_600)
        assert rm._daily_start == 9_600

    def test_symbol_daily_pnl_resets_on_new_day(self):
        rp = RiskParams(max_symbol_daily_loss=0.02)
        rm = RiskManager(params=rp, equity=10_000)
        rm.record_trade_pnl("BTC/USDT:USDT", -300.0)
        # Simulate day rollover
        with patch("risk.manager.date") as mock_date:
            mock_date.today.return_value = date.today() + timedelta(days=1)
            rm.update_equity(9_700)
        # Per-symbol P&L should have been cleared
        ok, _ = rm.can_trade(symbol="BTC/USDT:USDT")
        assert ok

    def test_invalid_equity_update_halts_without_overwriting_last_value(self):
        rm = RiskManager(equity=10_000)
        rm.update_equity(0)
        assert rm.equity == 10_000
        assert rm._halted is True

    def test_malformed_equity_update_halts_without_raising(self):
        rm = RiskManager(equity=10_000)
        rm.update_equity("bad")
        assert rm.equity == 10_000
        assert rm._halted is True


class TestSnapshotRestore:
    @pytest.mark.parametrize("snapshot", [[], ["bad"], "bad"])
    def test_rejects_non_mapping_snapshot_transactionally(self, snapshot):
        rm = RiskManager(equity=10_000)
        rm._consec_losses = 2
        assert rm.restore_snapshot(snapshot) is False
        assert rm._consec_losses == 2

    def test_rejects_invalid_equity_values_transactionally(self):
        rm = RiskManager(equity=10_000)
        assert rm.restore_snapshot({"equity": 0, "peak_equity": 0, "daily_start": 0}) is False
        assert rm.equity == 10_000
        assert rm._peak_equity == 10_000

    @pytest.mark.parametrize("equity", [True, "10000"])
    def test_rejects_coerced_equity_snapshot_values(self, equity):
        rm = RiskManager(equity=10_000)
        assert rm.restore_snapshot({"equity": equity}) is False
        assert rm.equity == 10_000

    @pytest.mark.parametrize("pnl", [True, "-10"])
    def test_rejects_coerced_symbol_pnl_snapshot_values(self, pnl):
        rm = RiskManager(equity=10_000)
        assert rm.restore_snapshot({"symbol_daily_pnl": {"BTC": pnl}}) is False
        assert rm._symbol_daily_pnl == {}

    def test_peak_cannot_restore_below_equity(self):
        rm = RiskManager(equity=10_000)
        assert rm.restore_snapshot({
            "equity": 12_000, "peak_equity": 9_000, "daily_start": 10_000,
        }) is True
        assert rm._peak_equity == 12_000

    @pytest.mark.parametrize("consec_losses", [1.5, True, -1])
    def test_rejects_invalid_consecutive_loss_snapshot_transactionally(self, consec_losses):
        rm = RiskManager(equity=10_000)
        rm._consec_losses = 2
        assert rm.restore_snapshot({"consec_losses": consec_losses}) is False
        assert rm._consec_losses == 2


# ── check_rrr ─────────────────────────────────────────────────────────────────

class TestCheckRRR:
    def test_accepts_good_rrr(self):
        rm = RiskManager()
        assert rm.check_rrr(entry=100, sl=98, tp=103, side="long")  # RRR = 1.5

    def test_accepts_good_short_rrr(self):
        assert RiskManager().check_rrr(entry=100, sl=102, tp=97, side="short")

    def test_rejects_bad_rrr(self):
        rm = RiskManager()
        assert not rm.check_rrr(entry=100, sl=98, tp=101, side="long")  # RRR = 0.5

    def test_rejects_zero_risk(self):
        rm = RiskManager()
        assert not rm.check_rrr(entry=100, sl=100, tp=103, side="long")

    @pytest.mark.parametrize(
        ("entry", "sl", "tp", "side"),
        [
            (100, 102, 104, "long"),
            (100, 98, 96, "long"),
            (100, 98, 96, "short"),
            (100, 102, 104, "short"),
            (100, 98, 103, "sideways"),
            (100, 98, float("nan"), "long"),
        ],
    )
    def test_rejects_wrong_side_or_invalid_prices(self, entry, sl, tp, side):
        assert not RiskManager().check_rrr(entry, sl, tp, side)
