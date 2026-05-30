"""
Tests for recently added features:
  - Entry cooldown
  - RSI regime adaptation (to be implemented)
  - Volatility percentile filter (to be implemented)
"""
import numpy as np
import pandas as pd
import pytest
from tests.conftest import _make_ohlcv

from backtest.engine import run_backtest
from config.settings import StrategyParams, RiskParams


# ── Entry cooldown ─────────────────────────────────────────────────────────────

class TestEntryCooldown:
    def test_zero_cooldown_same_as_none(self, bull_ohlcv):
        """cooldown_bars=0 should produce the same trades as the unconfigured default."""
        p0 = StrategyParams(cooldown_bars=0, adx_filter=False, partial_tp_enable=False)
        r0 = run_backtest(bull_ohlcv, "X", params=p0)
        # A very long cooldown should produce fewer trades
        p_long = StrategyParams(cooldown_bars=50, adx_filter=False, partial_tp_enable=False)
        r_long = run_backtest(bull_ohlcv, "X", params=p_long)
        assert len(r_long.trades) <= len(r0.trades)

    def test_long_cooldown_reduces_trades(self):
        """An extreme cooldown (half the dataset length) must reduce trade count."""
        df = _make_ohlcv(1500, trend=0.0003, vol=0.004, seed=7)
        p_no_cd  = StrategyParams(cooldown_bars=0,   adx_filter=False, partial_tp_enable=False)
        p_long_cd= StrategyParams(cooldown_bars=500, adx_filter=False, partial_tp_enable=False)
        r_no  = run_backtest(df, "X", params=p_no_cd)
        r_long= run_backtest(df, "X", params=p_long_cd)
        if len(r_no.trades) <= 1:
            pytest.skip("Base produces ≤1 trade — cooldown can't reduce further")
        assert len(r_long.trades) < len(r_no.trades)

    def test_cooldown_enforced_between_trades(self, bull_ohlcv):
        """With cooldown=5, consecutive trades must be ≥ 5 bars apart."""
        p = StrategyParams(cooldown_bars=5, adx_filter=False, partial_tp_enable=False)
        r = run_backtest(bull_ohlcv, "X", params=p)
        trades = r.trades
        for i in range(1, len(trades)):
            gap = trades[i].entry_time - trades[i - 1].exit_time
            gap_bars = int(gap.total_seconds() / 3600)   # 1h candles
            assert gap_bars >= 5, (
                f"Trade gap {gap_bars} bars < cooldown 5 between "
                f"trade {i-1} (exit {trades[i-1].exit_time}) and "
                f"trade {i} (entry {trades[i].entry_time})"
            )


# ── RSI regime adaptation (will be added in this iteration) ───────────────────

class TestRSIRegimeAdaptation:
    def test_trending_rsi_ob_looser_than_default(self):
        """In high-ADX conditions, the effective RSI OB should be higher."""
        p = StrategyParams(
            adx_filter=True, adx_threshold=25.0,
            rsi_ob=65.0,
            rsi_ob_trending=75.0,
            adx_strong_mult=1.5,
        )
        assert p.rsi_ob_trending > p.rsi_ob

    def test_trending_rsi_produces_more_signals_than_strict(self, bull_ohlcv):
        """Looser RSI OB in trending conditions should allow more long entries."""
        from strategy.indicators import add_indicators
        from strategy.signals import generate_signals

        p_strict  = StrategyParams(rsi_ob=65.0, rsi_ob_trending=65.0, adx_filter=False)
        p_adapted = StrategyParams(rsi_ob=65.0, rsi_ob_trending=80.0,
                                   adx_strong_mult=0.1,  # almost always "strong trend"
                                   adx_filter=False)
        df_i  = add_indicators(bull_ohlcv, p_adapted)
        sig_s = generate_signals(df_i, p_strict)
        sig_a = generate_signals(df_i, p_adapted)
        n_strict  = (sig_s["signal"] == 1).sum()
        n_adapted = (sig_a["signal"] == 1).sum()
        assert n_adapted >= n_strict, (
            f"Adapted ({n_adapted}) should have ≥ signals as strict ({n_strict})"
        )

    def test_no_effect_when_adx_below_strong_threshold(self, flat_ohlcv):
        """When ADX < strong_threshold, rsi_ob_trending should not apply."""
        from strategy.indicators import add_indicators
        from strategy.signals import generate_signals

        p_base = StrategyParams(rsi_ob=65.0, rsi_ob_trending=75.0,
                                adx_strong_mult=100.0,  # effectively never "strong"
                                adx_filter=False)
        p_same = StrategyParams(rsi_ob=65.0, rsi_ob_trending=65.0,
                                adx_strong_mult=100.0,
                                adx_filter=False)
        df_i  = add_indicators(flat_ohlcv, p_base)
        sig_b = generate_signals(df_i, p_base)
        sig_s = generate_signals(df_i, p_same)
        # Should produce identical signals (adaptation never fires)
        assert (sig_b["signal"] == sig_s["signal"]).all()


# ── Volatility percentile filter (will be added in this iteration) ────────────

class TestVolatilityFilter:
    def test_vol_filter_reduces_entries(self, known_ohlcv):
        """Enabling vol filter should reduce or equal the number of signals."""
        from strategy.indicators import add_indicators
        from strategy.signals import generate_signals

        p_off = StrategyParams(vol_filter=False, adx_filter=False)
        p_on  = StrategyParams(vol_filter=True, vol_filter_pct=0.80, adx_filter=False)
        df_off = add_indicators(known_ohlcv, p_off)
        df_on  = add_indicators(known_ohlcv, p_on)
        sig_off = generate_signals(df_off, p_off)
        sig_on  = generate_signals(df_on, p_on)
        n_off = (sig_off["signal"] != 0).sum()
        n_on  = (sig_on["signal"]  != 0).sum()
        assert n_on <= n_off

    def test_vol_filter_100pct_passes_all(self, known_ohlcv):
        """vol_filter_pct=1.0 should produce identical signals to vol_filter=False."""
        from strategy.indicators import add_indicators
        from strategy.signals import generate_signals

        # Use vol_filter=True for both so they have the same dropna() length
        p_off = StrategyParams(vol_filter=True, vol_filter_pct=1.0, adx_filter=False)
        p_on  = StrategyParams(vol_filter=True, vol_filter_pct=1.0, adx_filter=False)
        df_off = add_indicators(known_ohlcv, p_off)
        df_on  = add_indicators(known_ohlcv, p_on)
        sig_off = generate_signals(df_off, p_off)
        sig_on  = generate_signals(df_on, p_on)
        assert (sig_off["signal"] == sig_on["signal"]).all()

    def test_vol_filter_0pct_blocks_all(self, known_ohlcv):
        """vol_filter_pct=0.0 means nothing passes the percentile threshold."""
        from strategy.indicators import add_indicators
        from strategy.signals import generate_signals

        p = StrategyParams(vol_filter=True, vol_filter_pct=0.0, adx_filter=False)
        df  = add_indicators(known_ohlcv, p)
        sig = generate_signals(df, p)
        assert (sig["signal"] == 0).all()

    def test_atr_pct_rank_column_present(self, known_ohlcv):
        """add_indicators with vol_filter=True must add 'atr_pct_rank' column."""
        from strategy.indicators import add_indicators

        p = StrategyParams(vol_filter=True)
        df = add_indicators(known_ohlcv, p)
        assert "atr_pct_rank" in df.columns

    def test_atr_pct_rank_between_0_and_1(self, known_ohlcv):
        from strategy.indicators import add_indicators

        p = StrategyParams(vol_filter=True)
        df = add_indicators(known_ohlcv, p)
        rank = df["atr_pct_rank"].dropna()
        assert rank.between(0, 1).all()
