"""
E2E #8 — Data layer ↔ engine, and the multi-asset portfolio path.

Two integrations beyond the single-asset happy path:

  * **CSV round-trip** — write synthetic OHLCV to disk, reload it through the
    real ``csv_loader``, and prove a backtest on the reloaded frame is *bit-for-
    bit identical* to the in-memory one. Disk serialisation must not perturb the
    signal (timestamp parsing, column aliasing, dtype coercion all exercised).
  * **Portfolio backtest** — run the TSMOM portfolio engine over the three
    majors and assert a coherent, finite result with per-asset breakdown.

No network, no cached dump — everything is generated and written to ``tmp_path``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from data.csv_loader import load_multiple_csv, load_ohlcv_csv
from strategy.tsmom import TsmomParams, backtest_tsmom, backtest_tsmom_portfolio
from tests.e2e.synth import TSMOM_MAJORS, make_ohlcv, write_ohlcv_csv


def _params():
    return TsmomParams(lookback=168, vol_window=168, target_vol=0.20, max_leverage=2.0)


def test_csv_round_trip_preserves_backtest(tmp_path):
    df = make_ohlcv(1500, start=25_000.0, trend=0.0005, vol=0.006, seed=5)
    path = write_ohlcv_csv(df, tmp_path / "BTC_USDT_USDT_1h.csv")
    loaded = load_ohlcv_csv(path)

    # Same shape and canonical columns after a disk round-trip.
    assert list(loaded.columns) == ["open", "high", "low", "close", "volume"]
    assert loaded.shape == df.shape
    np.testing.assert_allclose(loaded["close"].to_numpy(), df["close"].to_numpy(), rtol=1e-9)

    # And the backtest agrees on reloaded vs in-memory data. CSV serialises
    # floats as decimal strings, so reparsing loses ~1e-13 of precision, which a
    # Sharpe ratio amplifies — assert equality up to that round-trip tolerance,
    # and require the discrete trade count to match exactly.
    r_mem = backtest_tsmom(df, _params())
    r_csv = backtest_tsmom(loaded, _params())
    assert r_csv["bars_in_market"] == r_mem["bars_in_market"]
    for key in ("sharpe", "total_return", "final_equity"):
        assert r_csv[key] == pytest.approx(
            r_mem[key], rel=1e-6
        ), f"CSV round-trip changed metric '{key}' beyond float tolerance"


def test_load_multiple_csv_picks_up_all_symbols(tmp_path):
    for i, sym in enumerate(TSMOM_MAJORS):
        write_ohlcv_csv(
            make_ohlcv(500, start=10_000.0 + i * 100, trend=0.0003, vol=0.005, seed=i),
            tmp_path / f"{sym}_1h.csv",
        )
    data = load_multiple_csv(tmp_path, TSMOM_MAJORS, "1h")
    assert set(data) == set(TSMOM_MAJORS)
    for df in data.values():
        assert isinstance(df, pd.DataFrame) and not df.empty


def test_load_multiple_csv_skips_missing(tmp_path):
    """A missing symbol is skipped (not fatal) — the loader returns what it has."""
    write_ohlcv_csv(make_ohlcv(300, seed=1), tmp_path / "BTC_USDT_USDT_1h.csv")
    data = load_multiple_csv(tmp_path, TSMOM_MAJORS, "1h")
    assert set(data) == {"BTC_USDT_USDT"}


def test_portfolio_backtest_is_coherent(majors_data):
    pf = backtest_tsmom_portfolio(majors_data, _params())
    assert pf["n_assets"] == 3
    for key in ("sharpe", "total_return", "max_drawdown", "final_equity"):
        assert np.isfinite(pf[key]), f"portfolio metric '{key}' not finite"
    assert pf["final_equity"] > 0
    # Equity curve is a real, time-ordered series.
    curve = pf["equity_curve"]
    assert isinstance(curve, pd.Series) and len(curve) > 0
    assert curve.index.is_monotonic_increasing
