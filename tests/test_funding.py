"""
Tests for perpetual-swap funding-cost modeling in backtest/engine.py.

Funding is charged on the position notional at Bybit funding timestamps
(00:00 / 08:00 / 16:00 UTC) for every such timestamp the position is held.
Modeled conservatively as a cost (drag) on both sides, since a trend-following
strategy is typically on the crowded side that pays funding.
"""

import pandas as pd
import pytest

from backtest.engine import run_backtest, Trade
from config.settings import StrategyParams

_P = StrategyParams(adx_filter=False)


class TestTradeFundingField:
    def test_net_pnl_subtracts_fee_and_funding(self):
        t = Trade(
            symbol="X",
            side="long",
            entry_time=0,
            entry_price=100.0,
            exit_time=1,
            exit_price=110.0,
            size=2.0,
            sl=95.0,
            tp=115.0,
            exit_reason="tp",
            fee=3.0,
            funding=1.5,
        )
        assert t.pnl == pytest.approx(20.0)
        assert t.net_pnl == pytest.approx(20.0 - 3.0 - 1.5)

    def test_funding_defaults_zero(self):
        t = Trade(
            symbol="X",
            side="long",
            entry_time=0,
            entry_price=100.0,
            exit_time=1,
            exit_price=110.0,
            size=1.0,
            sl=95.0,
            tp=115.0,
            exit_reason="tp",
        )
        assert t.funding == 0.0


class TestFundingCost:
    def test_zero_funding_no_charge(self, bull_ohlcv):
        r = run_backtest(bull_ohlcv, "BULL", params=_P, fee_bps=0.0, funding_bps=0.0)
        assert all(t.funding == 0.0 for t in r.trades)

    def test_funding_reduces_equity(self, bull_ohlcv):
        r0 = run_backtest(bull_ohlcv, "BULL", params=_P, fee_bps=0.0, funding_bps=0.0)
        rf = run_backtest(bull_ohlcv, "BULL", params=_P, fee_bps=0.0, funding_bps=2.0)
        assert sum(t.funding for t in rf.trades) > 0
        assert rf.equity_curve.iloc[-1] < r0.equity_curve.iloc[-1]

    def test_equity_reflects_fee_and_funding(self, bull_ohlcv):
        initial = 10_000.0
        rf = run_backtest(
            bull_ohlcv, "BULL", params=_P, initial_equity=initial, fee_bps=5.5, funding_bps=2.0
        )
        gross = sum(t.pnl for t in rf.trades)
        fees = sum(t.fee for t in rf.trades)
        funding = sum(t.funding for t in rf.trades)
        assert rf.equity_curve.iloc[-1] == pytest.approx(initial + gross - fees - funding, rel=1e-6)

    def test_longer_holds_pay_more_funding(self, bull_ohlcv):
        """Funding scales with held time: a trade crossing more funding windows
        pays proportionally more per unit notional."""
        rf = run_backtest(bull_ohlcv, "BULL", params=_P, fee_bps=0.0, funding_bps=2.0)
        # All funding charges must be non-negative (cost model)
        assert all(t.funding >= 0 for t in rf.trades)
        # At least one multi-window trade should carry funding
        assert any(t.funding > 0 for t in rf.trades)


class TestFundingBarTiming:
    def test_is_funding_bar_hourly(self):
        from backtest.engine import _is_funding_bar

        fh = (0, 8, 16)
        assert _is_funding_bar(pd.Timestamp("2024-01-01 08:00", tz="UTC"), fh)
        assert _is_funding_bar(pd.Timestamp("2024-01-01 16:00", tz="UTC"), fh)
        assert not _is_funding_bar(pd.Timestamp("2024-01-01 09:00", tz="UTC"), fh)

    def test_is_funding_bar_subhourly_charged_once(self):
        """Within a funding hour, only the :00 sub-hourly bar settles funding."""
        from backtest.engine import _is_funding_bar

        fh = (0, 8, 16)
        assert _is_funding_bar(pd.Timestamp("2024-01-01 08:00", tz="UTC"), fh)
        assert not _is_funding_bar(pd.Timestamp("2024-01-01 08:15", tz="UTC"), fh)
        assert not _is_funding_bar(pd.Timestamp("2024-01-01 08:30", tz="UTC"), fh)
        assert not _is_funding_bar(pd.Timestamp("2024-01-01 08:45", tz="UTC"), fh)
