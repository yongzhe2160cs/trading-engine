"""Branch coverage for the config-toggled paths in strategy/signals.py and
strategy/indicators.py — the filter on/off branches the default-params tests
don't exercise (non-adaptive RSI, vol/edge/adaptive-SL filters off, the regime
filter, short-only bias, and the higher-timeframe ADX)."""

from __future__ import annotations

import pytest

from config.settings import StrategyParams
from data.synthetic import make_gbm_series
from strategy.indicators import add_indicators, adaptive_sl_mult
from strategy.signals import generate_signals

_VALID = {-1, 0, 1}


def _frame(p, seed=5, days=150):
    return add_indicators(make_gbm_series(days=days, seed=seed), p)


# ── signals.py filter-off branches ───────────────────────────────────────────


def test_all_optional_filters_off_and_nonadaptive_rsi():
    # Hits the else-branches: constant RSI bounds, vol filter off, constant
    # SL/TP multipliers, edge filter off.
    p = StrategyParams(
        vol_filter=False,
        atr_sl_adaptive=False,
        min_edge_filter=False,
        rsi_ob_trending=65,  # == rsi_ob default → non-adaptive RSI path
        rsi_os_trending=35,  # == rsi_os default
    )
    sig = generate_signals(_frame(p), p)
    assert set(sig["signal"].unique()).issubset(_VALID)
    # SL/TP present and correctly oriented on the trades that did fire.
    longs = sig[sig["signal"] == 1]
    if not longs.empty:
        assert (longs["sl_price"] < longs["close"]).all()


def test_regime_filter_enabled_uses_regime_columns():
    p = StrategyParams(regime_filter=True)
    df = _frame(p)
    # indicators.py computes the regime columns under the flag …
    assert "regime_bull" in df.columns and "regime_bear" in df.columns
    # … and signals.py reads them.
    sig = generate_signals(df, p)
    assert set(sig["signal"].unique()).issubset(_VALID)


def test_short_only_suppresses_long_entries():
    p = StrategyParams(short_only=True, long_only=False)
    sig = generate_signals(_frame(p), p)
    assert (sig["signal"] != 1).all()  # long_cond forced False


# ── indicators.py higher-timeframe ADX branch ────────────────────────────────


def test_htf_adx_resamples_and_fills():
    p = StrategyParams(htf_adx=True, adx_filter=True, htf_resample="4h")
    df = _frame(p)
    assert "adx" in df.columns
    assert df["adx"].notna().any()  # HTF series reindexed/ffilled onto 1h bars


# ── adaptive_sl_mult guard branch ────────────────────────────────────────────


def test_adaptive_sl_mult_nan_rank_returns_base():
    p = StrategyParams(atr_sl_adaptive=True)
    assert adaptive_sl_mult(float("nan"), p) == p.atr_sl_mult


def test_adaptive_sl_mult_disabled_returns_base():
    p = StrategyParams(atr_sl_adaptive=False)
    assert adaptive_sl_mult(0.95, p) == p.atr_sl_mult


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
