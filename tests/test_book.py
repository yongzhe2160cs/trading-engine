"""Tests for the Book v2 composition layer (``strategy/book.py``).

Invariants from ``docs/design_book_v2.md``:
  * all-off config ⇒ targets == equal-capital TSMOM positions (regression guard);
  * capital="hrp" ⇒ per-bar capital weights long-only and sum to 1;
  * a forced-closed regime gate ⇒ the whole book goes to cash (targets 0);
  * leak check: perturbing the LAST bar leaves every earlier target unchanged;
  * latest_book_targets equals the last row of book_target_series.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from analysis.portfolio_opt import sleeve_returns
from strategy.book import BookConfig, book_target_series, latest_book_targets
from strategy.regime import RegimeParams
from strategy.tsmom import TsmomParams, tsmom_signals


def _ohlcv(n, seed):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.standard_normal(n) * 0.01))
    idx = pd.date_range("2022-01-01", periods=n, freq="h")
    return pd.DataFrame(
        {"close": close, "open": close, "high": close, "low": close, "volume": 1.0}, index=idx
    )


def _book(n=4000):
    return {"BTC": _ohlcv(n, 1), "ETH": _ohlcv(n, 2), "SOL": _ohlcv(n, 3)}


def _tsmom():
    return TsmomParams(lookback=720, vol_window=336, rebalance=24)


def test_all_off_reduces_to_equal_capital_tsmom():
    data = _book()
    cfg = BookConfig(tsmom=_tsmom(), capital="equal", regime=None, components=None)
    out = book_target_series(data, cfg)
    targets = out["targets"]

    # reconstruct the equal-capital TSMOM book directly: (1/N) * each sleeve's
    # tsmom position, on the same common index.
    rets = sleeve_returns(data, _tsmom())
    expected = {}
    for sym, df in data.items():
        sig = tsmom_signals(df, _tsmom())
        expected[sym] = sig["position"]
    exp = pd.DataFrame(expected).loc[targets.index, targets.columns] / 3.0
    pd.testing.assert_frame_equal(targets, exp, check_names=False, atol=1e-9)


def test_hrp_capital_weights_sum_to_one():
    data = _book()
    cfg = BookConfig(tsmom=_tsmom(), capital="hrp", hrp_window=720, hrp_rebalance=24)
    out = book_target_series(data, cfg)
    W = out["capital_weights"]
    assert np.allclose(W.sum(axis=1), 1.0)
    assert (W.to_numpy() >= -1e-12).all()


def test_hrp_differs_from_equal_but_same_shape():
    data = _book()
    eq = book_target_series(data, BookConfig(tsmom=_tsmom(), capital="equal"))["targets"]
    hrp = book_target_series(data, BookConfig(tsmom=_tsmom(), capital="hrp"))["targets"]
    assert eq.shape == hrp.shape
    # HRP weights are not constant 1/3, so the composed book must differ somewhere
    assert not np.allclose(eq.to_numpy(), hrp.to_numpy())


def test_closed_regime_gate_forces_cash():
    data = _book()
    # thresholds that make the OFF-trigger trivially true and re-entry impossible,
    # with persist=1 so the gate closes as soon as features exist → book to cash.
    rp = RegimeParams(
        w_health=336,
        w_corr=168,
        h_off=10.0,  # health always < h_off  → OFF condition always met
        h_on=10.0,  # health never > h_on    → never re-enter on health
        rho_off=-10.0,  # corr always > rho_off → OFF condition always met
        rho_on=-10.0,  # corr never < rho_on   → never re-enter on corr
        persist=1,
    )
    out = book_target_series(data, BookConfig(tsmom=_tsmom(), regime=rp))
    gate = out["gate"]
    targets = out["targets"]
    # once warmed up the gate is closed; those bars must be all-cash
    closed = gate[gate == 0.0].index
    assert len(closed) > 0
    assert (targets.loc[closed].abs().to_numpy() < 1e-12).all()


def test_open_regime_gate_is_noop():
    data = _book()
    # thresholds that can never trigger OFF → gate stays open → == no-regime book
    rp = RegimeParams(h_off=-1e9, rho_off=1e9, persist=72, w_health=336, w_corr=168)
    with_gate = book_target_series(data, BookConfig(tsmom=_tsmom(), regime=rp))["targets"]
    no_gate = book_target_series(data, BookConfig(tsmom=_tsmom(), regime=None))["targets"]
    pd.testing.assert_frame_equal(with_gate, no_gate, atol=1e-9)


def test_targets_are_leak_free():
    # Perturbing the last bar's price must not change any earlier target row.
    data = _book(n=3000)
    cfg = BookConfig(tsmom=_tsmom(), capital="hrp", regime=RegimeParams(w_health=336, w_corr=168))
    base = book_target_series(data, cfg)["targets"]

    perturbed = {sym: df.copy() for sym, df in data.items()}
    for df in perturbed.values():
        df.iloc[-1, df.columns.get_loc("close")] *= 1.5
    pert = book_target_series(perturbed, cfg)["targets"]

    common = base.index.intersection(pert.index)[:-1]  # all but the last shared bar
    pd.testing.assert_frame_equal(base.loc[common], pert.loc[common], atol=1e-12)


def test_latest_matches_last_row():
    data = _book()
    cfg = BookConfig(tsmom=_tsmom(), capital="hrp")
    series = book_target_series(data, cfg)
    latest = latest_book_targets(data, cfg)
    last_row = series["targets"].iloc[-1]
    for sym in series["targets"].columns:
        assert latest[sym]["target_weight"] == float(last_row[sym])
        assert latest[sym]["asof"] == series["targets"].index[-1]


def test_composition_identity_holds():
    # targets == gate · capital_weights · sleeve_positions, exactly.
    data = _book()
    cfg = BookConfig(tsmom=_tsmom(), capital="hrp", regime=RegimeParams(w_health=336, w_corr=168))
    out = book_target_series(data, cfg)
    recomposed = (
        out["sleeve_positions"].multiply(out["capital_weights"]).multiply(out["gate"], axis=0)
    )
    pd.testing.assert_frame_equal(out["targets"], recomposed, atol=1e-12)
