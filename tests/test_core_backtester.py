"""Tests for core/backtester.py (event-driven Backtester).

Headline regression: the dead/double-counting cash-bookkeeping line

    self.cash += (p['entry_price'] * p['size']) + net_pnl if long else ...

ran *in addition* to the clean bookkeeping block right below it, so for a
long trade the exit proceeds were added to cash twice -> inflated equity.

The universal correctness property we pin down: when the account is flat at
the end of the run, final equity must equal initial capital plus the sum of
realised per-trade net PnL. The double-count violates this.
"""
import numpy as np
import pandas as pd
import pytest

from core.backtester import Backtester
from core.strategy import BaseStrategy


class OneShotLongStrategy(BaseStrategy):
    """Deterministic strategy: one long entry, one signal-driven exit.

    Indicators are stubbed so neither the trailing stop, the EMA exit, nor
    SL/TP fire — the trade opens at `entry_bar` and closes at `exit_bar`,
    leaving the account flat afterwards.
    """

    def __init__(self, entry_bar=5, exit_bar=20):
        super().__init__(name="OneShotLong")
        self.entry_bar = entry_bar
        self.exit_bar = exit_bar
        # attributes the Backtester reads off the strategy
        self.atr_multiplier = 2.0
        self.risk_pc = 0.01
        self.enable_shorting = False
        self.ema_fast_period = 9

    def calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["atr"] = 1.0
        # equal fast/slow EMAs so the "ema_fast < ema_slow" exit never fires
        df["ema_fast"] = df["close"]
        df["ema_slow"] = df["close"]
        return df

    def generate_signal(self, df: pd.DataFrame, current_idx: int) -> int:
        if current_idx == self.entry_bar:
            return 1
        if current_idx == self.exit_bar:
            return -1
        return 0


def flat_market(n=40, price=100.0):
    idx = pd.date_range("2021-01-01", periods=n, freq="1h")
    return pd.DataFrame(
        {"open": price, "high": price, "low": price, "close": price,
         "volume": 1.0},
        index=idx,
    )


def test_long_trade_cash_is_not_double_counted():
    """Flat-at-end ⇒ final_equity == initial + Σ net_pnl. Exposes the
    double-counted exit proceeds in the dead cash-bookkeeping line."""
    bt = Backtester(initial_capital=10_000.0)
    strat = OneShotLongStrategy(entry_bar=5, exit_bar=20)
    res = bt.run(flat_market(40), strat)

    trades = res["trades"]
    assert len(trades) == 1, f"expected exactly one round-trip, got {len(trades)}"

    expected_equity = 10_000.0 + sum(t["net_pnl"] for t in trades)
    assert res["metrics"]["final_equity"] == pytest.approx(expected_equity, abs=1e-6)
    # sanity: the proceeds were ~5000; a double-count would land near 15000
    assert res["metrics"]["final_equity"] < 11_000.0


def test_net_profit_matches_final_equity():
    bt = Backtester(initial_capital=10_000.0)
    res = bt.run(flat_market(40), OneShotLongStrategy())
    m = res["metrics"]
    assert m["net_profit_usd"] == pytest.approx(m["final_equity"] - 10_000.0, abs=1e-6)


def test_equity_history_length_and_finiteness():
    bt = Backtester(initial_capital=10_000.0)
    df = flat_market(40)
    res = bt.run(df, OneShotLongStrategy())
    # one equity sample per bar
    assert len(res["charts"]["equity"]) == len(df)
    assert all(np.isfinite(pt["value"]) for pt in res["charts"]["equity"])
    assert res["metrics"]["final_equity"] > 0


def test_no_trades_preserves_capital():
    """A strategy that never signals leaves equity exactly at initial capital."""
    class Flat(OneShotLongStrategy):
        def generate_signal(self, df, current_idx):
            return 0

    bt = Backtester(initial_capital=10_000.0)
    res = bt.run(flat_market(40), Flat())
    assert res["trades"] == []
    assert res["metrics"]["final_equity"] == pytest.approx(10_000.0, abs=1e-9)
    assert res["metrics"]["total_trades"] == 0


def test_run_is_deterministic():
    bt = Backtester(initial_capital=10_000.0)
    df = flat_market(40)
    a = bt.run(df, OneShotLongStrategy())["metrics"]["final_equity"]
    b = bt.run(df, OneShotLongStrategy())["metrics"]["final_equity"]
    assert a == b


def test_real_strategy_smoke_runs():
    """End-to-end with the real VATFMRStrategy on a random walk: it must
    produce a well-formed result with positive, finite equity."""
    from core.strategy import VATFMRStrategy

    rng = np.random.default_rng(1)
    n = 600
    idx = pd.date_range("2021-01-01", periods=n, freq="1h")
    close = 100 + np.cumsum(rng.normal(0, 0.5, n))
    df = pd.DataFrame(
        {
            "open": close,
            "high": close + np.abs(rng.normal(0, 0.3, n)),
            "low": close - np.abs(rng.normal(0, 0.3, n)),
            "close": close,
            "volume": rng.uniform(10, 100, n),
        },
        index=idx,
    )
    bt = Backtester(initial_capital=10_000.0)
    res = bt.run(df, VATFMRStrategy())
    m = res["metrics"]
    assert m["final_equity"] > 0
    assert np.isfinite(m["sharpe_ratio"])
    assert np.isfinite(m["max_drawdown_pc"])
    assert m["total_trades"] >= 0


@pytest.mark.parametrize(
    ("kwargs", "label"),
    [
        ({"initial_capital": 0}, "initial_capital"),
        ({"initial_capital": float("nan")}, "initial_capital"),
        ({"initial_capital": True}, "initial_capital"),
        ({"fee_rate": -0.01}, "fee_rate"),
        ({"fee_rate": 1.0}, "fee_rate"),
        ({"slippage_rate": float("inf")}, "slippage_rate"),
        ({"slippage_rate": 1.0}, "slippage_rate"),
        ({"risk_reward_ratio": 0}, "risk_reward_ratio"),
    ],
)
def test_rejects_invalid_accounting_controls(kwargs, label):
    with pytest.raises(ValueError, match=label):
        Backtester(**kwargs)


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("close", float("nan")),
        ("close", 0),
        ("volume", -1),
        ("high", 99),
        ("low", 101),
    ],
)
def test_rejects_invalid_market_rows(column, value):
    frame = flat_market()
    frame.loc[frame.index[0], column] = value
    with pytest.raises(ValueError, match="invalid OHLCV"):
        Backtester().run(frame, OneShotLongStrategy())


def test_rejects_missing_market_columns():
    with pytest.raises(ValueError, match="missing OHLCV"):
        Backtester().run(flat_market().drop(columns=["volume"]), OneShotLongStrategy())


@pytest.mark.parametrize("index_transform", [lambda index: index[::-1], lambda index: index[:-1].append(index[-2:-1])])
def test_rejects_invalid_market_chronology(index_transform):
    frame = flat_market()
    frame.index = index_transform(frame.index)
    with pytest.raises(ValueError, match="ordered and unique"):
        Backtester().run(frame, OneShotLongStrategy())
