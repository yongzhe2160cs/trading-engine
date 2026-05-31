"""Supplementary tests for live/paper.py — short TP, no-price/flat guards, the
public-ccxt price source, cancel/ohlcv passthroughs. Complements test_paper.py
(long SL/TP, short SL, close, update-SL)."""

from __future__ import annotations

import sys
import types

import pytest

from config.settings import EXCHANGE_ID
from live.paper import PaperBroker


def _broker(tmp_path, price_fn):
    return PaperBroker(initial_equity=10_000.0, price_fn=price_fn, log_file=tmp_path / "p.log")


# ── short take-profit fill ───────────────────────────────────────────────────


def test_short_take_profit_fill(tmp_path):
    px = {"v": 100.0}
    b = _broker(tmp_path, lambda s: px["v"])
    b.place_order("X", "sell", 1.0, sl_price=110.0, tp_price=95.0, limit_price=100.0)
    px["v"] = 90.0  # crosses the below-entry take-profit
    assert b.get_position("X") is None
    assert b.fills[-1]["reason"] == "take-profit"
    assert b.fills[-1]["pnl"] > 0  # short closed below entry → profit


# ── place_order / close_position guards ──────────────────────────────────────


def test_place_order_skipped_without_price(tmp_path):
    b = _broker(tmp_path, lambda s: None)  # no price and no limit_price
    assert b.place_order("X", "buy", 1.0, sl_price=98.0, tp_price=106.0) is None
    assert "X" not in b.positions


def test_close_position_when_flat_returns_none(tmp_path):
    b = _broker(tmp_path, lambda s: 100.0)
    assert b.close_position("X", "long", 1.0) is None


def test_close_position_uses_entry_when_price_unavailable(tmp_path):
    # When the live price can't be fetched, the close falls back to the entry
    # price (flat PnL) rather than crashing.
    b = PaperBroker(price_fn=lambda s: None, log_file=tmp_path / "p.log")
    b.place_order("X", "buy", 1.0, sl_price=98.0, tp_price=106.0, limit_price=100.0)
    out = b.close_position("X", "long", 1.0)
    assert out is not None
    assert b.fills[-1]["exit"] == pytest.approx(100.0)
    assert b.fills[-1]["pnl"] == pytest.approx(0.0)


# ── cancel_all (no-op log) ───────────────────────────────────────────────────


def test_cancel_all_is_logged_noop(tmp_path):
    b = _broker(tmp_path, lambda s: 100.0)
    assert b.cancel_all("X") is None  # logs only; returns nothing


# ── public ccxt price source (price_fn=None) ─────────────────────────────────


def test_public_exchange_lazy_init_and_sandbox(tmp_path, monkeypatch):
    created: dict = {}

    class _FakeEx:
        def __init__(self, cfg):
            created["cfg"] = cfg

        def set_sandbox_mode(self, on):
            created["sandbox"] = on

    fake_ccxt = types.ModuleType("ccxt")
    setattr(fake_ccxt, EXCHANGE_ID, _FakeEx)
    monkeypatch.setitem(sys.modules, "ccxt", fake_ccxt)

    b = PaperBroker(price_fn=lambda s: 1.0, testnet=True, log_file=tmp_path / "p.log")
    ex = b._public_exchange()
    assert isinstance(ex, _FakeEx)
    assert created["sandbox"] is True  # testnet → sandbox mode
    assert b._public_exchange() is ex  # cached on second call


def test_price_from_public_exchange(tmp_path):
    b = PaperBroker(price_fn=None, log_file=tmp_path / "p.log")

    class _FakeEx:
        def fetch_ticker(self, symbol):
            return {"last": "123.5"}

    b._exchange = _FakeEx()
    assert b._price("X") == pytest.approx(123.5)


def test_price_fetch_failure_returns_none(tmp_path):
    b = PaperBroker(price_fn=None, log_file=tmp_path / "p.log")

    class _FakeEx:
        def fetch_ticker(self, symbol):
            raise RuntimeError("network down")

    b._exchange = _FakeEx()
    assert b._price("X") is None


def test_fetch_ohlcv_delegates_to_exchange(tmp_path):
    b = PaperBroker(price_fn=lambda s: 1.0, log_file=tmp_path / "p.log")

    class _FakeEx:
        def fetch_ohlcv(self, symbol, timeframe, limit):
            return [[1, 2, 3, 4, 5, 6]]

    b._exchange = _FakeEx()
    assert b.fetch_ohlcv("X", "1h", limit=10) == [[1, 2, 3, 4, 5, 6]]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
