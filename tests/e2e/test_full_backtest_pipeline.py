"""
E2E #1 — Full backtest pipeline.

Data → signal generation → backtest → report (metrics) → deploy-gate check, as a
single deterministic run on seeded BTC-like data. This is the "one command, one
result" smoke test that proves the whole research stack wires together and the
TSMOM edge clears a minimum bar on a clean trend.

No network, no API keys, no cached dump — the price series is generated in-test.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from strategy.tsmom import TsmomParams, tsmom_signals, backtest_tsmom


def test_backtest_pipeline_sharpe_on_btc(btc_uptrend):
    """Run the TSMOM backtest end-to-end on a seeded BTC uptrend and assert the
    headline metrics are well-formed and the edge clears Sharpe > 0.3."""
    df = btc_uptrend
    params = TsmomParams(lookback=168, vol_window=168, target_vol=0.20, max_leverage=2.0)

    # ── signal generation ────────────────────────────────────────────────
    sig = tsmom_signals(df, params)
    assert list(sig.columns) == ["direction", "vol", "weight", "position"] or {
        "direction",
        "vol",
        "weight",
        "position",
    }.issubset(sig.columns)
    assert not sig["position"].isna().all(), "signal produced no positions at all"

    # ── backtest ─────────────────────────────────────────────────────────
    result = backtest_tsmom(df, params)

    # ── report (metrics dict) is complete and finite ─────────────────────
    for key in ("sharpe", "total_return", "max_drawdown", "final_equity", "equity_curve"):
        assert key in result, f"metrics missing '{key}'"
    assert np.isfinite(result["sharpe"]), "Sharpe is not finite"
    assert result["final_equity"] > 0
    assert result["bars_in_market"] > 0, "strategy never took a position"

    # ── deploy gate: the headline assertion ──────────────────────────────
    sharpe = float(result["sharpe"])
    assert sharpe > 0.3, f"expected Sharpe > 0.3 on a clean BTC uptrend, got {sharpe:.3f}"


def test_equity_curve_is_consistent_with_metrics(btc_uptrend):
    """The reported final_equity must match the tail of the equity curve, and the
    curve must be monotonic in time (a real series, not a stub)."""
    params = TsmomParams(lookback=168, vol_window=168)
    result = backtest_tsmom(btc_uptrend, params)

    curve = result["equity_curve"]
    assert isinstance(curve, pd.Series)
    assert len(curve) > 0
    assert curve.index.is_monotonic_increasing
    assert float(curve.iloc[-1]) == result["final_equity"]


def test_flat_market_has_no_blowup():
    """On a trendless series the strategy must not manufacture a huge edge — a
    sanity guard that the Sharpe>0.3 pass above is signal, not a bug."""
    from tests.e2e.synth import make_ohlcv

    flat = make_ohlcv(2000, start=20_000.0, trend=0.0, vol=0.004, seed=99)
    result = backtest_tsmom(flat, TsmomParams(lookback=168, vol_window=168))
    # Final equity should stay within a sane band (no 10x, no wipeout) and the
    # whole metrics dict must remain finite.
    assert np.isfinite(result["sharpe"])
    assert 0.2 < result["final_equity"] / 10_000.0 < 5.0
