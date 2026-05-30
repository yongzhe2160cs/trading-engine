"""
Tests for strategy/signals.py
"""
import numpy as np
import pandas as pd
import pytest
from tests.conftest import _make_ohlcv

from strategy.indicators import add_indicators
from strategy.signals import generate_signals
from config.settings import StrategyParams


def _enriched(df, **kwargs):
    p = StrategyParams(**kwargs)
    df_ind = add_indicators(df, p)
    return generate_signals(df_ind, p), p


class TestGenerateSignals:
    def test_returns_required_columns(self, known_ohlcv):
        sig, _ = _enriched(known_ohlcv)
        for col in ["signal", "sl_price", "tp_price"]:
            assert col in sig.columns

    def test_signal_values_in_set(self, known_ohlcv):
        sig, _ = _enriched(known_ohlcv)
        assert set(sig["signal"].unique()).issubset({-1, 0, 1})

    def test_sl_tp_nan_where_no_signal(self, known_ohlcv):
        sig, _ = _enriched(known_ohlcv)
        no_trade = sig["signal"] == 0
        assert sig.loc[no_trade, "sl_price"].isna().all()
        assert sig.loc[no_trade, "tp_price"].isna().all()

    def test_long_sl_below_close(self, known_ohlcv):
        sig, _ = _enriched(known_ohlcv)
        longs = sig[sig["signal"] == 1]
        if not longs.empty:
            assert (longs["sl_price"] < longs["close"]).all()

    def test_short_sl_above_close(self, known_ohlcv):
        sig, _ = _enriched(known_ohlcv)
        shorts = sig[sig["signal"] == -1]
        if not shorts.empty:
            assert (shorts["sl_price"] > shorts["close"]).all()

    def test_long_tp_above_close(self, known_ohlcv):
        sig, _ = _enriched(known_ohlcv)
        longs = sig[sig["signal"] == 1]
        if not longs.empty:
            assert (longs["tp_price"] > longs["close"]).all()

    def test_short_tp_below_close(self, known_ohlcv):
        sig, _ = _enriched(known_ohlcv)
        shorts = sig[sig["signal"] == -1]
        if not shorts.empty:
            assert (shorts["tp_price"] < shorts["close"]).all()

    def test_adx_filter_reduces_signals(self, bull_ohlcv):
        """Enabling ADX filter should produce fewer or equal signals."""
        sig_on,  _ = _enriched(bull_ohlcv, adx_filter=True,  adx_threshold=25.0)
        sig_off, _ = _enriched(bull_ohlcv, adx_filter=False)
        n_on  = (sig_on["signal"]  != 0).sum()
        n_off = (sig_off["signal"] != 0).sum()
        assert n_on <= n_off

    def test_no_signal_when_adx_threshold_very_high(self, known_ohlcv):
        """ADX threshold=100 should block virtually all trades."""
        sig, _ = _enriched(known_ohlcv, adx_filter=True, adx_threshold=100.0)
        assert (sig["signal"] == 0).all()

    def test_rrr_is_at_least_one(self, known_ohlcv):
        """Every trade must have reward ≥ 1.5× risk by construction."""
        sig, p = _enriched(known_ohlcv)
        trades = sig[sig["signal"] != 0].copy()
        if trades.empty:
            pytest.skip("No signals on this dataset")
        risk   = (trades["close"] - trades["sl_price"]).abs()
        reward = (trades["tp_price"] - trades["close"]).abs()
        rrr    = reward / risk.replace(0, float("nan"))
        assert (rrr.dropna() >= p.atr_tp_mult / p.atr_sl_mult - 0.01).all()

    def test_bull_ohlcv_produces_long_signals(self, bull_ohlcv):
        """Strong uptrend should generate at least some long signals."""
        sig, _ = _enriched(bull_ohlcv, adx_filter=False)
        assert (sig["signal"] == 1).any()

    def test_bear_ohlcv_produces_short_signals(self, bear_ohlcv):
        """Strong downtrend should generate at least some short signals.

        long_only is the shipped default (crypto long-drift), so shorts must be
        explicitly re-enabled to exercise the short-signal path."""
        sig, _ = _enriched(bear_ohlcv, adx_filter=False, long_only=False)
        assert (sig["signal"] == -1).any()

    def test_long_only_suppresses_shorts(self, bear_ohlcv):
        """Default long_only must zero out short signals on a downtrend."""
        sig, _ = _enriched(bear_ohlcv, adx_filter=False)  # long_only default True
        assert not (sig["signal"] == -1).any()

    def test_state_entry_fires_more_than_cross(self, bull_ohlcv):
        """entry_mode='state' participates while the regime holds, so it must
        produce at least as many long signals as the crossover-only mode."""
        sig_cross, _ = _enriched(bull_ohlcv, adx_filter=False, entry_mode="cross")
        sig_state, _ = _enriched(bull_ohlcv, adx_filter=False, entry_mode="state")
        assert (sig_state["signal"] == 1).sum() >= (sig_cross["signal"] == 1).sum()
        assert (sig_state["signal"] == 1).any()

    def test_signal_is_zero_when_rsi_overbought(self, bull_ohlcv):
        """With extremely low RSI OB threshold, no longs should be allowed."""
        sig, _ = _enriched(bull_ohlcv, rsi_ob=1.0, adx_filter=False)
        assert (sig["signal"] != 1).all()
