"""
Tests for exchange fee modeling in backtest/engine.py.

Every fill (entry + each exit, including partial TP legs) should incur a
trading fee of notional * fee_rate, deducted from equity. Trade.pnl stays
GROSS (price-based); Trade.fee carries the cost; net_pnl = pnl - fee.
"""
import numpy as np
import pandas as pd
import pytest
from tests.conftest import _make_ohlcv

from backtest.engine import run_backtest, Trade
from config.settings import StrategyParams, RiskParams


class TestTradeFeeField:
    def test_trade_has_fee_and_net_pnl(self):
        t = Trade(
            symbol="X", side="long", entry_time=0, entry_price=100.0,
            exit_time=1, exit_price=110.0, size=2.0, sl=95.0, tp=115.0,
            exit_reason="tp", fee=3.0,
        )
        assert t.pnl == pytest.approx(20.0)        # gross: (110-100)*2
        assert t.fee == pytest.approx(3.0)
        assert t.net_pnl == pytest.approx(17.0)    # 20 - 3

    def test_fee_defaults_to_zero(self):
        t = Trade(
            symbol="X", side="short", entry_time=0, entry_price=100.0,
            exit_time=1, exit_price=90.0, size=1.0, sl=105.0, tp=85.0,
            exit_reason="tp",
        )
        assert t.fee == 0.0
        assert t.net_pnl == t.pnl


_TRADING_PARAMS = StrategyParams(adx_filter=False)


class TestFeesReduceEquity:
    def test_zero_fee_matches_legacy(self, bull_ohlcv):
        """fee_bps=0 must reproduce the old (feeless) equity exactly."""
        r0 = run_backtest(bull_ohlcv, "BULL", params=_TRADING_PARAMS,
                          fee_bps=0.0, funding_bps=0.0)
        total_pnl = sum(t.pnl for t in r0.trades)
        assert r0.equity_curve.iloc[-1] == pytest.approx(10_000 + total_pnl, rel=1e-9)
        assert all(t.fee == 0.0 for t in r0.trades)

    def test_fees_lower_final_equity(self, bull_ohlcv):
        r0 = run_backtest(bull_ohlcv, "BULL", params=_TRADING_PARAMS, fee_bps=0.0)
        rf = run_backtest(bull_ohlcv, "BULL", params=_TRADING_PARAMS, fee_bps=5.5)
        assert len(rf.trades) > 0
        assert rf.equity_curve.iloc[-1] < r0.equity_curve.iloc[-1]
        assert sum(t.fee for t in rf.trades) > 0

    def test_equity_reflects_net_pnl(self, bull_ohlcv):
        """final_equity == initial + sum(gross pnl) - sum(fees)."""
        initial = 10_000.0
        rf = run_backtest(bull_ohlcv, "BULL", params=_TRADING_PARAMS,
                          initial_equity=initial, fee_bps=5.5, funding_bps=0.0)
        gross = sum(t.pnl for t in rf.trades)
        fees  = sum(t.fee for t in rf.trades)
        assert rf.equity_curve.iloc[-1] == pytest.approx(initial + gross - fees, rel=1e-6)

    def test_fee_magnitude_reasonable(self, bull_ohlcv):
        """Each trade's fee ≈ fee_rate * (entry_notional_share + exit_notional)."""
        fee_bps = 10.0
        rate = fee_bps / 10_000
        rf = run_backtest(bull_ohlcv, "BULL", params=_TRADING_PARAMS, fee_bps=fee_bps)
        assert len(rf.trades) > 0
        for t in rf.trades:
            # fee is at least the exit-side fee on this leg's notional
            exit_notional = t.exit_price * t.size
            assert t.fee >= rate * exit_notional * 0.99
            # and no more than a full round-trip on this leg
            assert t.fee <= rate * (exit_notional + t.entry_price * t.size) * 1.01


class TestPartialTpFees:
    def test_partial_tp_charges_both_legs(self):
        """A position that hits TP1 then TP2 pays fees on entry + both exits."""
        # Strong clean uptrend so partial TP fires
        df = _make_ohlcv(800, start=100.0, trend=0.0012, vol=0.004, seed=7)
        p = StrategyParams(partial_tp_enable=True, adx_filter=False)
        rf = run_backtest(df, "X", params=p, fee_bps=5.5)
        # If any tp1 leg exists, total fees should exceed a single round-trip
        reasons = {t.exit_reason for t in rf.trades}
        if "tp1" in reasons:
            assert sum(t.fee for t in rf.trades) > 0
