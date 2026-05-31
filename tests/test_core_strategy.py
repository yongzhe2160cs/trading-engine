"""Tests for core/strategy.py (VATFMRStrategy).

Focus: the look-ahead bug in calculate_indicators, which used to backfill
(`df.bfill`) the warmup NaNs with FUTURE indicator values.
"""
import numpy as np
import pandas as pd
import pytest

from core.strategy import VATFMRStrategy, BaseStrategy


def make_ohlcv(n=300, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2021-01-01", periods=n, freq="1h")
    # gentle random walk
    close = 100 + np.cumsum(rng.normal(0, 0.5, n))
    high = close + np.abs(rng.normal(0, 0.3, n))
    low = close - np.abs(rng.normal(0, 0.3, n))
    open_ = close + rng.normal(0, 0.2, n)
    vol = rng.uniform(10, 100, n)
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": vol},
        index=idx,
    )


def test_indicators_warmup_rows_are_nan_not_backfilled():
    """Rolling indicators must be NaN during their warmup window.

    Regression test for the look-ahead `df.bfill()`: backfilling replaced the
    leading NaNs with the first *future* valid value, leaking information from
    later bars into the start of the series.
    """
    strat = VATFMRStrategy()
    out = strat.calculate_indicators(make_ohlcv(300))

    # RSI uses a 14-bar rolling mean -> first 13 rows have no valid value.
    assert out["rsi"].iloc[: strat.rsi_period - 1].isna().all()
    # Bollinger mid is a 20-bar rolling mean.
    assert out["bb_mid"].iloc[: strat.bb_period - 1].isna().all()
    # ATR is a 14-bar rolling mean of true range.
    assert out["atr"].iloc[: strat.atr_period - 1].isna().all()


def test_indicators_are_causal():
    """The indicator value at bar t must depend only on data up to bar t.

    Truncating the series after bar t must not change the value at bar t.
    Backfilling would make early values depend on later bars.
    """
    strat = VATFMRStrategy()
    df = make_ohlcv(300, seed=3)
    full = strat.calculate_indicators(df)
    # recompute on a prefix that still clears the warmup window
    cut_at = 200
    prefix = strat.calculate_indicators(df.iloc[:cut_at])
    for col in ("rsi", "bb_mid", "bb_upper", "bb_lower", "atr"):
        a = full[col].iloc[:cut_at].dropna()
        b = prefix[col].dropna()
        common = a.index.intersection(b.index)
        pd.testing.assert_series_equal(
            a.loc[common], b.loc[common], check_names=False, atol=1e-9
        )


def test_indicators_columns_present():
    strat = VATFMRStrategy()
    out = strat.calculate_indicators(make_ohlcv(120))
    for col in ("ema_long", "ema_fast", "ema_slow", "rsi", "bb_mid",
                "bb_upper", "bb_lower", "bb_bandwidth", "atr"):
        assert col in out.columns
    # temp TR columns must have been dropped
    for tmp in ("tr1", "tr2", "tr3", "tr"):
        assert tmp not in out.columns


def test_rsi_bounded():
    strat = VATFMRStrategy()
    out = strat.calculate_indicators(make_ohlcv(400, seed=5))
    rsi = out["rsi"].dropna()
    assert (rsi >= -1e-9).all() and (rsi <= 100 + 1e-9).all()


def test_generate_signal_warmup_returns_zero():
    strat = VATFMRStrategy()
    out = strat.calculate_indicators(make_ohlcv(300))
    # any bar inside the longest warmup window must yield no signal
    assert strat.generate_signal(out, 5) == 0
    assert strat.generate_signal(out, strat.ema_long_period - 1) == 0


def test_generate_signal_returns_valid_values():
    strat = VATFMRStrategy()
    out = strat.calculate_indicators(make_ohlcv(600, seed=9))
    seen = {strat.generate_signal(out, i) for i in range(len(out))}
    assert seen.issubset({-1, 0, 1})
    # shorting disabled by default -> never emits -1
    assert -1 not in seen


def test_base_strategy_is_abstract():
    with pytest.raises(TypeError):
        BaseStrategy()  # cannot instantiate ABC with abstract methods


@pytest.mark.parametrize(
    ("kwargs", "label"),
    [
        ({"ema_fast_period": 0}, "ema_fast_period"),
        ({"ema_fast_period": True}, "ema_fast_period"),
        ({"ema_fast_period": 21}, "ema_fast_period"),
        ({"bb_std": float("nan")}, "bb_std"),
        ({"bb_std": 0}, "bb_std"),
        ({"rsi_oversold": 70, "rsi_overbought": 70}, "RSI thresholds"),
        ({"rsi_oversold": -1}, "RSI thresholds"),
        ({"atr_multiplier": float("inf")}, "atr_multiplier"),
        ({"atr_multiplier": 0}, "atr_multiplier"),
        ({"risk_pc": 0}, "risk_pc"),
        ({"risk_pc": 1.01}, "risk_pc"),
        ({"enable_shorting": 1}, "enable_shorting"),
    ],
)
def test_rejects_invalid_strategy_controls(kwargs, label):
    with pytest.raises(ValueError, match=label):
        VATFMRStrategy(**kwargs)
