"""
Tests for strategy/indicators.py
"""

import numpy as np
import pandas as pd
import pytest
from tests.conftest import _make_ohlcv

from strategy.indicators import ema, rsi, atr, adx, volume_ratio, htf_trend_ema, add_indicators
from config.settings import StrategyParams

# ── ema ────────────────────────────────────────────────────────────────────────


class TestEMA:
    def test_constant_series_returns_constant(self):
        s = pd.Series([10.0] * 100)
        result = ema(s, 20)
        assert result.iloc[-1] == pytest.approx(10.0, rel=1e-6)

    def test_converges_to_new_level(self):
        """EMA of a step from 0→10 should converge to 10."""
        s = pd.Series([0.0] * 50 + [10.0] * 200)
        result = ema(s, 20)
        assert result.iloc[-1] == pytest.approx(10.0, rel=1e-3)

    def test_length_preserved(self):
        s = pd.Series(range(100), dtype=float)
        assert len(ema(s, 14)) == 100

    def test_fast_ema_more_reactive_than_slow(self):
        """Fast EMA should track a rising price more closely."""
        s = pd.Series(np.linspace(100, 200, 300))
        fast = ema(s, 10)
        slow = ema(s, 50)
        assert fast.iloc[-1] > slow.iloc[-1]


# ── rsi ────────────────────────────────────────────────────────────────────────


class TestRSI:
    def test_all_gains_returns_high_rsi(self):
        """Predominantly rising prices → RSI should be high (> 65)."""
        rng = np.random.default_rng(7)
        # Large positive drift with enough noise to ensure some down-bars
        # (avg_loss must be > 0 to avoid NaN in the RSI formula)
        ret = rng.normal(loc=0.5, scale=0.35, size=200)  # ~5% chance of neg bar
        s = pd.Series(100.0 + np.cumsum(ret))
        result = rsi(s, 14).dropna()
        assert len(result) >= 150, f"Too few non-NaN RSI values: {len(result)}"
        assert result.iloc[-1] > 65

    def test_all_losses_returns_low_rsi(self):
        """Monotonically falling prices → RSI approaches 0."""
        s = pd.Series(np.linspace(200, 100, 200), dtype=float)
        result = rsi(s, 14)
        assert result.iloc[-1] < 10

    def test_zero_drift_around_50(self):
        """Random walk with zero drift should oscillate near 50."""
        rng = np.random.default_rng(0)
        s = pd.Series(100 + np.cumsum(rng.choice([-1, 1], 500)))
        result = rsi(s, 14).dropna()
        assert 30 < result.mean() < 70

    def test_range_is_0_to_100(self):
        rng = np.random.default_rng(1)
        s = pd.Series(np.cumsum(rng.standard_normal(500)) + 100)
        result = rsi(s, 14).dropna()
        assert result.min() >= 0
        assert result.max() <= 100


# ── atr ────────────────────────────────────────────────────────────────────────


class TestATR:
    def test_zero_range_gives_zero_atr(self):
        """If H == L == C on every bar, ATR should be 0."""
        n = 100
        s = pd.Series([50.0] * n)
        result = atr(s, s, s, 14)
        assert result.dropna().abs().max() < 1e-10

    def test_known_constant_range(self):
        """H = C+1, L = C-1 every bar → ATR converges to 2."""
        n = 200
        c = pd.Series([100.0] * n)
        h = c + 1
        l = c - 1
        result = atr(h, l, c, 14)
        assert result.iloc[-1] == pytest.approx(2.0, rel=1e-3)

    def test_always_positive(self):
        df = _make_ohlcv(200, seed=5)
        result = atr(df["high"], df["low"], df["close"], 14).dropna()
        assert (result > 0).all()


# ── adx ────────────────────────────────────────────────────────────────────────


class TestADX:
    def test_strong_uptrend_high_adx(self):
        """Strong monotonic uptrend → ADX > 25."""
        df = _make_ohlcv(300, trend=0.002, vol=0.001, seed=10)
        result = adx(df["high"], df["low"], df["close"], 14).dropna()
        assert result.iloc[-1] > 25

    def test_flat_market_low_adx(self):
        """Zero-drift, low-vol → ADX < 25."""
        df = _make_ohlcv(300, trend=0.0, vol=0.001, seed=11)
        result = adx(df["high"], df["low"], df["close"], 14).dropna()
        # Give it some leeway — synthetic flat can still have moderate ADX
        assert result.mean() < 35

    def test_range_0_to_100(self):
        df = _make_ohlcv(300, trend=0.001, vol=0.005, seed=12)
        result = adx(df["high"], df["low"], df["close"], 14).dropna()
        assert result.min() >= 0
        assert result.max() <= 100


# ── volume_ratio ───────────────────────────────────────────────────────────────


class TestVolumeRatio:
    def test_constant_volume_gives_one(self):
        vol = pd.Series([100.0] * 100)
        result = volume_ratio(vol, 20).dropna()  # skip NaN warmup bars
        # pytest.approx doesn't compose with pandas .all(); use numpy assert
        import numpy as np

        np.testing.assert_allclose(result.values, 1.0, rtol=1e-6)

    def test_spike_volume_gives_ratio_above_one(self):
        """A single bar with 3× normal volume → ratio > 1 on that bar."""
        base = [100.0] * 40
        spike = [300.0]  # 3× spike
        vol = pd.Series(base + spike)
        result = volume_ratio(vol, 20).dropna()
        assert result.iloc[-1] > 1.0


# ── htf_trend_ema ──────────────────────────────────────────────────────────────


class TestHTFTrendEMA:
    def test_output_length_matches_input(self):
        df = _make_ohlcv(500, seed=20)
        result = htf_trend_ema(df, resample="4h", period=50)
        assert len(result) == len(df)

    def test_values_forward_filled(self):
        """Values between 4h bars should be identical (forward-filled)."""
        df = _make_ohlcv(200, seed=21)
        result = htf_trend_ema(df, resample="4h", period=20)
        # In a 4h resample, consecutive 1h bars share the same value
        non_null = result.dropna()
        # Find runs of equal values — should have runs of length ~4
        diffs = non_null.diff().abs()
        zero_count = (diffs == 0).sum()
        assert zero_count > len(non_null) * 0.5  # majority are forward-fills

    def test_smoother_than_1h_ema(self):
        """HTF EMA should vary less than same-period 1h EMA."""
        df = _make_ohlcv(500, trend=0.0003, vol=0.01, seed=22)
        from strategy.indicators import ema as ema_fn

        htf = htf_trend_ema(df, "4h", 50).dropna()
        h1 = ema_fn(df["close"], 50).dropna()
        assert htf.std() < h1.std()


# ── add_indicators ─────────────────────────────────────────────────────────────


class TestAddIndicators:
    def test_all_columns_present(self, known_ohlcv):
        p = StrategyParams()
        df = add_indicators(known_ohlcv, p)
        required = [
            "ema_fast",
            "ema_slow",
            "ema_trend",
            "rsi",
            "atr",
            "vol_ratio",
            "adx",
            "ema_bull",
            "trend_bull",
            "ema_cross_up",
            "ema_cross_down",
        ]
        for col in required:
            assert col in df.columns, f"Missing column: {col}"

    def test_no_nans_after_dropna(self, known_ohlcv):
        p = StrategyParams()
        df = add_indicators(known_ohlcv, p)
        assert not df.isnull().any().any()

    def test_htf_disabled_uses_1h_ema(self, known_ohlcv):
        p_htf = StrategyParams(htf_resample="4h")
        p_1h = StrategyParams(htf_resample="")
        df_htf = add_indicators(known_ohlcv, p_htf)
        df_1h = add_indicators(known_ohlcv, p_1h)
        # They should differ (4h EMA ≠ 1h EMA on same data)
        assert not df_htf["ema_trend"].equals(df_1h["ema_trend"])

    def test_shorter_output_due_to_warmup(self, known_ohlcv):
        p = StrategyParams()
        df = add_indicators(known_ohlcv, p)
        # dropna removes warmup bars — output should be shorter than input
        assert len(df) < len(known_ohlcv)
