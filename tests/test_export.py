"""
Tests for analysis/export.py — trade-journal export.
"""

import numpy as np
import pandas as pd
import pytest

from dataclasses import replace
from config.settings import STRATEGY
from data.synthetic import make_gbm_series
from backtest.engine import run_backtest
from analysis.export import trades_to_df, save_trades_csv

P = replace(STRATEGY, adx_filter=False)


@pytest.fixture(scope="module")
def result():
    return run_backtest(make_gbm_series(days=300, seed=44), "BTC", params=P)


def test_df_has_row_per_trade(result):
    df = trades_to_df(result)
    assert len(df) == len(result.trades)
    for col in ("entry_time", "exit_price", "net_pnl", "fee", "funding", "R", "exit_reason"):
        assert col in df.columns


def test_net_pnl_matches_trades(result):
    df = trades_to_df(result)
    assert df["net_pnl"].sum() == pytest.approx(sum(t.net_pnl for t in result.trades))


def test_gross_minus_costs_equals_net(result):
    df = trades_to_df(result)
    recomputed = df["gross_pnl"] - df["fee"] - df["funding"]
    np.testing.assert_allclose(recomputed.values, df["net_pnl"].values, atol=1e-9)


def test_hold_hours_nonnegative(result):
    df = trades_to_df(result)
    assert (df["hold_hours"].dropna() >= 0).all()


def test_save_csv_roundtrip(result, tmp_path):
    p = save_trades_csv(result, tmp_path / "trades.csv")
    assert p.exists()
    loaded = pd.read_csv(p)
    assert len(loaded) == len(result.trades)
    assert "net_pnl" in loaded.columns


def test_empty_result_empty_df():
    empty = run_backtest(
        make_gbm_series(days=40, seed=1),
        "X",
        params=STRATEGY.__class__(adx_filter=True, adx_threshold=100),
    )
    df = trades_to_df(empty)
    assert len(df) == 0
