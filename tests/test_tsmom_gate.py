"""
Tests for analysis.tsmom_gate — the combined TSMOM deploy go/no-go.

Uses small synthetic books (no real-data dependency) to verify the gate's
COMBINING logic: PASS requires both the return-level book bar and the SOL fold
bar; a clean trend should pass, pure noise should fail. The underlying
statistical primitives are tested in test_significance.py / test_edge_gate.py.
"""
import argparse

import numpy as np
import pandas as pd
import pytest

from strategy.tsmom import TsmomParams
from analysis.tsmom_gate import (
    _bootstrap_count_arg,
    _cost_bps_arg,
    _fold_count_arg,
    deploy_gate,
    book_return_level,
    sol_fold_verdict,
)


def _trend_df(n, start, end, noise, seed):
    rng = np.random.default_rng(seed)
    base = np.linspace(start, end, n)
    close = base * np.exp(np.cumsum(rng.normal(0, noise, n)))
    idx = pd.date_range("2021-01-01", periods=n, freq="1h", tz="UTC")
    return pd.DataFrame({"close": close}, index=idx)


def _params():
    # Short windows so synthetic folds have enough in-market bars.
    return TsmomParams(lookback=48, vol_window=48, rebalance=24)


def test_book_return_level_returns_pass_flag():
    data = {"BTC_USDT_USDT": _trend_df(4000, 100, 400, 0.01, 1),
            "ETH_USDT_USDT": _trend_df(4000, 100, 500, 0.01, 2),
            "SOL_USDT_USDT": _trend_df(4000, 100, 600, 0.01, 3)}
    rep = book_return_level(data, _params(), 5.5, 5.0, 0.0, n_boot=300)
    assert "passes" in rep and isinstance(rep["passes"], bool)
    assert "nw_p" in rep and "boot_ci_low" in rep


def test_sol_fold_verdict_shape():
    df = _trend_df(6000, 100, 800, 0.008, 4)
    v = sol_fold_verdict(df, _params(), 5.5, 5.0, 0.0, folds=6)
    assert v["verdict"] in ("PASS", "FAIL", "INSUFFICIENT")


def test_gate_fails_on_pure_noise():
    # Zero-drift random walks → no momentum edge → gate must not PASS.
    rng = np.random.default_rng(9)
    def noise_df(seed):
        c = 100 * np.exp(np.cumsum(np.random.default_rng(seed).normal(0, 0.01, 5000)))
        idx = pd.date_range("2021-01-01", periods=5000, freq="1h", tz="UTC")
        return pd.DataFrame({"close": c}, index=idx)
    data = {"BTC_USDT_USDT": noise_df(1), "ETH_USDT_USDT": noise_df(2),
            "SOL_USDT_USDT": noise_df(3)}
    r = deploy_gate(data, _params(), 5.5, 5.0, 0.0, folds=6, n_boot=300)
    assert r["passed"] is False


def test_gate_requires_both_bars():
    # The overall verdict is the AND of the two sub-verdicts.
    data = {"BTC_USDT_USDT": _trend_df(5000, 100, 400, 0.01, 5),
            "ETH_USDT_USDT": _trend_df(5000, 100, 500, 0.01, 6),
            "SOL_USDT_USDT": _trend_df(5000, 100, 700, 0.01, 7)}
    r = deploy_gate(data, _params(), 5.5, 5.0, 0.0, folds=6, n_boot=300)
    book_pass = r["book_return_level"]["passes"]
    fold_pass = r["sol_fold"].get("verdict") == "PASS"
    assert r["passed"] == (book_pass and fold_pass)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"folds": 0},
        {"folds": True},
        {"n_boot": 0},
        {"n_boot": True},
        {"fee_bps": float("nan")},
        {"slippage_bps": float("inf")},
        {"funding_bps": -1},
        {"funding_bps": True},
        {"iv_overlay": "bad"},
    ],
)
def test_gate_rejects_invalid_workloads(kwargs):
    with pytest.raises(ValueError):
        deploy_gate({}, **kwargs)


def test_sol_fold_verdict_rejects_invalid_folds_before_using_data():
    with pytest.raises(ValueError, match="folds"):
        sol_fold_verdict(None, _params(), 0, 0, 0, folds=0)


@pytest.mark.parametrize("parser", [_fold_count_arg, _bootstrap_count_arg])
def test_gate_cli_parsers_reject_zero(parser):
    with pytest.raises(argparse.ArgumentTypeError):
        parser("0")


@pytest.mark.parametrize("value", ["-1", "101", "nan", "inf"])
def test_gate_cost_parser_rejects_invalid_values(value):
    with pytest.raises(argparse.ArgumentTypeError, match="fee_bps"):
        _cost_bps_arg("fee_bps")(value)
