"""Tests for live portfolio sizing in :class:`live.tsmom_trader.TsmomTrader`.

Covers the three sizing modes (equal / mvo / risk-parity) and each dynamic-risk
overlay (vol-regime, drawdown circuit breaker, correlation-aware sizing), all
driven through a fake broker with mock OHLCV / signal inputs.
"""

from __future__ import annotations

import dataclasses
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analysis.portfolio_opt import build_weights, sleeve_returns
from config.settings import RiskParams
from execution.broker import PositionQuery, PositionStatus
from live.tsmom_trader import TsmomTrader
from strategy.tsmom import TsmomParams

REPO_ROOT = Path(__file__).resolve().parents[1]

# Small TSMOM params so a few hundred synthetic bars yield real sleeve returns.
TP = TsmomParams(lookback=24, vol_window=24, target_vol=0.20, max_leverage=1.0, rebalance=1)
WINDOW = 60
SYMBOLS = ["BTC_USDT_USDT", "ETH_USDT_USDT", "SOL_USDT_USDT"]


# --------------------------------------------------------------------------- #
# Fakes / builders
# --------------------------------------------------------------------------- #
class FakeBroker:
    def __init__(self, status=PositionStatus.CLOSED, position=None):
        self.status = status
        self.position = position
        self.orders: list[tuple] = []

    def get_position_state(self, symbol):
        return PositionQuery(self.status, self.position)

    def place_market_order(self, symbol, side, size):
        self.orders.append((symbol, side, size))
        return {"id": "ok"}


def _ohlcv(closes: np.ndarray) -> pd.DataFrame:
    idx = pd.date_range("2025-01-01", periods=len(closes), freq="1h", tz="UTC")
    return pd.DataFrame({"close": closes}, index=idx)


def _trend(n: int = 240, start: float = 100.0, end: float = 200.0) -> pd.DataFrame:
    return _ohlcv(np.linspace(start, end, n))


def _from_returns(rets: list[float], start: float = 100.0) -> pd.DataFrame:
    px = start * np.cumprod(1.0 + np.asarray([0.0] + rets))
    return _ohlcv(px)


def _data(*frames: pd.DataFrame) -> dict:
    return dict(zip(SYMBOLS, frames))


def _trader(broker=None, **kw) -> TsmomTrader:
    kw.setdefault("params", TP)
    kw.setdefault("weight_window", WINDOW)
    return TsmomTrader(broker or FakeBroker(), **kw)


# --------------------------------------------------------------------------- #
# Constructor / contract
# --------------------------------------------------------------------------- #
def test_invalid_sizing_mode_rejected():
    with pytest.raises(ValueError):
        TsmomTrader(FakeBroker(), sizing_mode="kelly")


@pytest.mark.parametrize("mode", ["equal", "mvo", "risk-parity"])
def test_sizing_modes_accepted(mode):
    assert _trader(sizing_mode=mode).sizing_mode == mode


# --------------------------------------------------------------------------- #
# Sizing modes
# --------------------------------------------------------------------------- #
def test_equal_mode_splits_capital_evenly():
    data = _data(_trend(), _trend(), _trend())
    trader = _trader(sizing_mode="equal")
    orders = trader.plan(data, 30_000)

    assert trader.last_weights == pytest.approx({s: 1 / 3 for s in SYMBOLS})
    assert trader.last_risk_scale == 1.0
    # Three identical up-trends → three equal-sized long (buy) orders.
    assert len(orders) == 3
    sizes = [o.size for o in orders]
    assert all(o.side == "buy" for o in orders)
    assert max(sizes) == pytest.approx(min(sizes), rel=1e-9)


def test_equal_mode_matches_legacy_behaviour():
    """Default trader must reproduce the historical equal-capital plan exactly."""
    data = _data(_trend(), _trend(), _trend())
    legacy_cap = 30_000 / 3
    orders = {o.symbol: o for o in _trader().plan(data, 30_000)}
    # desired = (equity/N) * position / price for each leg.
    from strategy.tsmom import latest_target_positions

    targets = latest_target_positions(data, TP)
    for ds, tgt in targets.items():
        price = float(data[ds]["close"].iloc[-1])
        expected = legacy_cap * float(tgt["position"]) / price
        sym = TsmomTrader._exchange_symbol(ds)
        assert orders[sym].target_contracts == pytest.approx(expected)


@pytest.mark.parametrize("mode", ["mvo", "risk-parity"])
def test_optimizer_weights_match_portfolio_opt(mode):
    # Two correlated legs + one independent → non-trivial optimiser weights.
    rng = np.random.default_rng(0)
    base = rng.normal(0, 0.01, 240)
    a = _from_returns((base + rng.normal(0, 0.002, 240)).tolist())
    b = _from_returns((base + rng.normal(0, 0.002, 240)).tolist())
    c = _from_returns(rng.normal(0.001, 0.02, 240).tolist())
    data = _data(a, b, c)

    trader = _trader(sizing_mode=mode)
    trader.plan(data, 30_000)

    # Replicate the trader's own weighting and confirm it is wired through.
    rets = sleeve_returns(data, TP)
    window = min(WINDOW, len(rets))
    warmup = min(window, max(len(rets) - 1, 1))
    scheme = "mvo" if mode == "mvo" else "risk_parity"
    last = build_weights(
        rets,
        scheme=scheme,
        window=window,
        rebalance=1,
        warmup=warmup,
        w_max=0.6,
        turnover_lambda=0.0,
    ).iloc[-1]
    expected = {s: max(float(last.get(s, 0.0)), 0.0) for s in SYMBOLS}
    total = sum(expected.values())
    expected = {s: v / total for s, v in expected.items()}

    assert trader.last_weights == pytest.approx(expected)
    assert sum(trader.last_weights.values()) == pytest.approx(1.0)
    assert all(w >= -1e-12 for w in trader.last_weights.values())


# --------------------------------------------------------------------------- #
# Dynamic-risk overlays
# --------------------------------------------------------------------------- #
def test_overlays_off_by_default():
    data = _data(_trend(), _trend(), _trend())
    trader = _trader()  # dynamic_risk=False
    trader.plan(data, 30_000)
    assert trader.last_risk_scale == 1.0
    assert trader.last_overlays == {}


def _equal_weight_rets(book_returns: list[float]) -> pd.DataFrame:
    """3 identical sleeve columns → equal-weighted book return == the input."""
    idx = pd.RangeIndex(len(book_returns) + 1)
    col = pd.Series(np.asarray([0.0] + book_returns), index=idx)
    return pd.DataFrame({s: col for s in SYMBOLS})


EQUAL_W = {s: 1 / 3 for s in SYMBOLS}


def test_drawdown_overlay_halves_at_10pct():
    rp = dataclasses.replace(RiskParams(), dd_scale_enable=True)
    trader = _trader(dynamic_risk=True, risk_params=rp)
    # ~flat, ramp up, then a -12% bar → drawdown in the soft band [10%, 15%).
    rets = _equal_weight_rets([0.0] * 40 + [0.01] * 10 + [-0.12])
    ov = trader._risk_overlays(rets, EQUAL_W, active=[])
    assert ov["drawdown"] == pytest.approx(0.5)
    assert ov["flat"] is False
    assert ov["combined"] == pytest.approx(0.5)


def test_drawdown_overlay_goes_flat_at_15pct():
    rp = dataclasses.replace(RiskParams(), dd_scale_enable=True)
    trader = _trader(dynamic_risk=True, risk_params=rp)
    # A -18% bar → drawdown past the hard band (>=15%) → flat.
    rets = _equal_weight_rets([0.0] * 40 + [0.01] * 10 + [-0.18])
    ov = trader._risk_overlays(rets, EQUAL_W, active=[])
    assert ov["drawdown"] == pytest.approx(0.0)
    assert ov["flat"] is True
    assert ov["combined"] == pytest.approx(0.0)


def test_vol_regime_overlay_top_quartile_halves():
    rp = dataclasses.replace(RiskParams(), vol_regime_enable=True)
    trader = _trader(dynamic_risk=True, risk_params=rp)
    # Calm then volatile → latest realised vol is in the top quartile.
    calm = [0.001 * (-1) ** i for i in range(120)]
    vol = [0.05 * (-1) ** i for i in range(30)]
    rets = _equal_weight_rets(calm + vol)
    ov = trader._risk_overlays(rets, EQUAL_W, active=[])
    assert ov["vol_regime"] == pytest.approx(0.5)


def test_vol_regime_overlay_bottom_quartile_levers_up():
    rp = dataclasses.replace(RiskParams(), vol_regime_enable=True)
    trader = _trader(dynamic_risk=True, risk_params=rp)
    # Volatile then calm → latest realised vol is in the bottom quartile.
    vol = [0.05 * (-1) ** i for i in range(120)]
    calm = [0.001 * (-1) ** i for i in range(30)]
    rets = _equal_weight_rets(vol + calm)
    ov = trader._risk_overlays(rets, EQUAL_W, active=[])
    assert ov["vol_regime"] == pytest.approx(1.5)


def test_correlation_overlay_discounts_when_btc_eth_both_signal():
    rp = dataclasses.replace(RiskParams(), corr_combined_enable=True)
    trader = _trader(dynamic_risk=True, risk_params=rp)
    rets = _equal_weight_rets([0.001 * (-1) ** i for i in range(80)])
    # BTC + ETH both active (correlated cluster) → ×0.5.
    two = trader._correlation_scale(["BTC_USDT_USDT", "ETH_USDT_USDT"], rp)
    assert two == pytest.approx(0.5)
    # All three correlated names active → 1 - 2*0.5 floored at 0.1.
    three = trader._correlation_scale(SYMBOLS, rp)
    assert three == pytest.approx(0.1)
    # A single name → no discount.
    assert trader._correlation_scale(["BTC_USDT_USDT"], rp) == pytest.approx(1.0)
    # Overlay reaches the combined scale.
    ov = trader._risk_overlays(rets, EQUAL_W, active=["BTC_USDT_USDT", "ETH_USDT_USDT"])
    assert ov["combined"] == pytest.approx(0.5)


def test_overlay_scales_order_sizes_end_to_end():
    """The combined risk scale must shrink the actual order sizes."""
    data = _data(_trend(), _trend(), _trend())
    base = {o.symbol: o.size for o in _trader().plan(data, 30_000)}

    rp = dataclasses.replace(RiskParams(), corr_combined_enable=True)
    trader = _trader(dynamic_risk=True, risk_params=rp)
    scaled = {o.symbol: o.size for o in trader.plan(data, 30_000)}

    # 3 correlated up-trends active → combined scale 0.1.
    assert trader.last_risk_scale == pytest.approx(0.1)
    for sym, size in scaled.items():
        assert size == pytest.approx(base[sym] * 0.1, rel=1e-9)


def test_flat_overlay_closes_open_positions(monkeypatch):
    """When the drawdown overlay says flat, every leg targets zero contracts."""
    broker = FakeBroker(PositionStatus.OPEN, {"contracts": 2.0, "side": "long"})
    trader = _trader(broker=broker, dynamic_risk=True)
    monkeypatch.setattr(trader, "_risk_overlays", lambda *a, **k: {"combined": 0.0, "flat": True})
    orders = trader.plan(_data(_trend(), _trend(), _trend()), 30_000)
    assert orders, "expected flattening orders"
    for o in orders:
        assert o.side == "sell"
        assert o.target_contracts == 0.0
        assert o.size == pytest.approx(2.0)


# --------------------------------------------------------------------------- #
# Full desired book (persisted-book path)
# --------------------------------------------------------------------------- #
def test_target_book_returns_full_desired_holdings():
    # target_book exposes every targeted sleeve's desired contracts (what the
    # daemon persists), including legs already on target — unlike plan().
    data = _data(_trend(), _trend(), _trend())
    book = _trader().target_book(data, 30_000)
    assert set(book) == {TsmomTrader._exchange_symbol(s) for s in SYMBOLS}
    assert all(v > 0 for v in book.values())  # three up-trends → all long


# --------------------------------------------------------------------------- #
# Sizing-weight fallbacks
# --------------------------------------------------------------------------- #
def test_sleeve_weights_fall_back_to_equal_when_optimiser_degenerate(monkeypatch):
    # A degenerate optimiser window (all-zero last row) must fall back to equal
    # weight rather than emit a zero-capital book.
    import live.tsmom_trader as mod

    zero = pd.DataFrame(0.0, index=pd.RangeIndex(5), columns=SYMBOLS)
    monkeypatch.setattr(mod, "build_weights", lambda *a, **k: zero)
    trader = _trader(sizing_mode="mvo")
    rets = sleeve_returns(_data(_trend(), _trend(), _trend()), TP)
    weights = trader._sleeve_weights(SYMBOLS, rets)
    assert weights == pytest.approx({s: 1 / 3 for s in SYMBOLS})


# --------------------------------------------------------------------------- #
# Overlay no-op / VaR / vol-rank guards
# --------------------------------------------------------------------------- #
def test_risk_overlays_no_op_when_no_returns():
    trader = _trader(dynamic_risk=True)
    for empty in (None, pd.DataFrame()):
        ov = trader._risk_overlays(empty, EQUAL_W, active=[])
        assert ov["combined"] == 1.0
        assert ov["flat"] is False


def test_var_overlay_applies_when_enabled():
    rp = dataclasses.replace(RiskParams(), var_enable=True, var_limit=0.05, var_confidence=0.95)
    trader = _trader(dynamic_risk=True, risk_params=rp)
    rets = _equal_weight_rets([0.01 * (-1) ** i for i in range(120)])
    ov = trader._risk_overlays(rets, EQUAL_W, active=[])
    assert np.isfinite(ov["var"]) and ov["var"] > 0
    # combined is the product of every overlay including the VaR cap.
    assert ov["combined"] == pytest.approx(
        ov["vol_regime"] * ov["drawdown"] * ov["correlation"] * ov["var"]
    )


def test_vol_rank_none_with_too_little_history():
    rp = dataclasses.replace(RiskParams(), vol_regime_window=20)
    short = pd.Series([0.01, -0.01, 0.0])  # rolling(20).std → all NaN → <2 after dropna
    assert TsmomTrader._vol_rank(short, rp) is None


def test_empty_sleeve_returns_disables_overlays(monkeypatch):
    # When sleeve_returns yields nothing, the trader sets rets=None and the
    # overlays no-op rather than crashing — the plan still gets produced.
    import live.tsmom_trader as mod

    monkeypatch.setattr(mod, "sleeve_returns", lambda *a, **k: pd.DataFrame())
    trader = _trader(dynamic_risk=True)
    orders = trader.plan(_data(_trend(), _trend(), _trend()), 30_000)
    assert trader.last_risk_scale == 1.0  # overlays off → no scaling
    assert orders  # plan still produced


# --------------------------------------------------------------------------- #
# Plan diffing / symbol formatting
# --------------------------------------------------------------------------- #
def test_plan_skips_legs_already_on_target():
    # A sideways market yields a flat (position 0) target; a flat broker is
    # already on target, so plan emits no order (the |delta|<1e-4 continue).
    flat = _ohlcv(np.full(240, 100.0))
    orders = _trader().plan(_data(flat, flat, flat), 30_000)
    assert orders == []


def test_exchange_symbol_passthrough_for_nonstandard():
    # Non "BASE_QUOTE_QUOTE" inputs are returned unchanged.
    assert TsmomTrader._exchange_symbol("BTCUSDT") == "BTCUSDT"
    assert TsmomTrader._exchange_symbol("BTC/USDT:USDT") == "BTC/USDT:USDT"


# --------------------------------------------------------------------------- #
# Execute path
# --------------------------------------------------------------------------- #
def test_rebalance_executes_orders_when_enabled():
    data = _data(_trend(), _trend(), _trend())
    broker = FakeBroker()
    orders = _trader(broker=broker, execute=True).rebalance(data, 30_000)
    assert orders
    assert len(broker.orders) == len(orders)


class _RejectBroker(FakeBroker):
    def place_market_order(self, symbol, side, size):
        return None  # exchange rejected the order


def test_rebalance_raises_when_order_rejected():
    data = _data(_trend(), _trend(), _trend())
    trader = _trader(broker=_RejectBroker(), execute=True)
    with pytest.raises(RuntimeError, match="rebalance order failed"):
        trader.rebalance(data, 30_000)


# --------------------------------------------------------------------------- #
# Bad-price guard (div-by-zero / NaN on the live sizing path)
# --------------------------------------------------------------------------- #
def _with_bad_last_close(frame: pd.DataFrame, bad: float) -> pd.DataFrame:
    """Copy ``frame`` with its final close replaced by a corrupt value."""
    out = frame.copy()
    out.iloc[-1, out.columns.get_loc("close")] = bad
    return out


@pytest.mark.parametrize("bad", [0.0, -5.0, float("nan"), float("inf")])
def test_target_book_holds_bad_price_leg_flat(bad):
    """A corrupt final close must not crash sizing — that sleeve is held flat
    while the others size normally (no ZeroDivisionError, no NaN contracts)."""
    bad_leg = _with_bad_last_close(_trend(), bad)
    data = _data(_trend(), _trend(), bad_leg)

    book = _trader(sizing_mode="equal").target_book(data, 30_000)

    bad_symbol = TsmomTrader._exchange_symbol(SYMBOLS[2])
    assert book[bad_symbol] == 0.0
    # The healthy sleeves are unaffected and still carry real, finite size.
    for good_symbol in (TsmomTrader._exchange_symbol(s) for s in SYMBOLS[:2]):
        assert np.isfinite(book[good_symbol])
        assert abs(book[good_symbol]) > 0.0


def test_plan_emits_no_order_for_bad_price_leg():
    """``plan`` must not place an order toward a sleeve it cannot price."""
    data = _data(_trend(), _trend(), _with_bad_last_close(_trend(), 0.0))
    orders = _trader(sizing_mode="equal").plan(data, 30_000)

    bad_symbol = TsmomTrader._exchange_symbol(SYMBOLS[2])
    assert all(o.symbol != bad_symbol for o in orders)
    # The two healthy legs still trade.
    assert len(orders) == 2


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def test_cli_exposes_sizing_flags():
    out = subprocess.run(
        [sys.executable, "run_tsmom_live.py", "--help"],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
    )
    assert out.returncode == 0
    assert "--sizing-mode" in out.stdout
    assert "--dynamic-risk" in out.stdout
    assert "risk-parity" in out.stdout
