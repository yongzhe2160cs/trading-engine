"""
E2E #5 — Data → signal consistency (determinism + no look-ahead).

Two guarantees the whole research/live stack relies on:

  * **Determinism** — the same data in gives bit-identical signals and backtest
    metrics out (no hidden randomness, no wall-clock dependence).
  * **No look-ahead** — appending one new bar can only change the *last* signal;
    every earlier signal must stay byte-for-byte identical. A strategy that
    revises history when a future bar arrives is silently peeking ahead.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from strategy.tsmom import TsmomParams, backtest_tsmom, tsmom_signals
from tests.e2e.synth import make_ohlcv


def _params():
    return TsmomParams(lookback=168, vol_window=168, target_vol=0.20, max_leverage=2.0)


def test_signals_are_bit_identical_across_runs():
    df = make_ohlcv(800, start=20_000.0, trend=0.0004, vol=0.006, seed=7)
    s1 = tsmom_signals(df, _params())
    s2 = tsmom_signals(df, _params())
    pd.testing.assert_frame_equal(s1, s2)


def test_backtest_metrics_are_deterministic():
    df = make_ohlcv(1500, start=20_000.0, trend=0.0005, vol=0.007, seed=11)
    r1 = backtest_tsmom(df, _params())
    r2 = backtest_tsmom(df, _params())
    for key in ("sharpe", "total_return", "max_drawdown", "final_equity", "bars_in_market"):
        assert r1[key] == r2[key], f"non-deterministic metric '{key}': {r1[key]} != {r2[key]}"
    pd.testing.assert_series_equal(r1["equity_curve"], r2["equity_curve"])


def test_no_look_ahead_when_appending_a_bar():
    """Computing signals on N bars vs N-1 bars must agree on the overlapping
    first N-1 rows — the new bar may only affect the final signal."""
    df = make_ohlcv(900, start=20_000.0, trend=0.0003, vol=0.006, seed=13)
    full = tsmom_signals(df, _params())
    shorter = tsmom_signals(df.iloc[:-1], _params())

    # Same index for the overlap, and identical values there.
    overlap = full.iloc[:-1]
    assert overlap.index.equals(shorter.index)
    for col in ("direction", "vol", "weight", "position"):
        np.testing.assert_allclose(
            overlap[col].to_numpy(),
            shorter[col].to_numpy(),
            equal_nan=True,
            err_msg=f"look-ahead detected: column '{col}' changed in history when a bar was appended",
        )


def test_no_look_ahead_is_robust_across_truncations():
    """Stronger: truncating the last K bars never rewrites the surviving tail,
    for several K — guards against windowed features leaking the future."""
    df = make_ohlcv(1000, start=20_000.0, trend=0.0004, vol=0.005, seed=17)
    base = tsmom_signals(df, _params())["position"]
    for k in (1, 5, 25):
        trunc = tsmom_signals(df.iloc[:-k], _params())["position"]
        np.testing.assert_allclose(
            base.iloc[:-k].to_numpy(),
            trunc.to_numpy(),
            equal_nan=True,
            err_msg=f"look-ahead detected when dropping the last {k} bars",
        )
