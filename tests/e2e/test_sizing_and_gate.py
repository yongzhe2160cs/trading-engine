"""
E2E #10 — Portfolio sizing modes, dynamic-risk overlay, and the pre-trade gate.

Covers the live-path knobs that sit between the raw TSMOM signal and the orders
actually sent:

  * the three sizing modes (``equal`` / ``risk-parity`` / ``mvo``) each produce a
    finite, signed book over the majors,
  * the opt-in ``dynamic_risk`` gross-exposure overlay never blows the book up,
  * the daemon's ``pre_trade_check`` veto (e.g. a deploy gate going no-go) skips
    the rebalance and *holds* the existing book — it must not flatten.

All in-memory; no exchange, no keys.
"""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np

from live.tsmom_daemon import TsmomDaemon
from live.tsmom_trader import TsmomTrader
from strategy.tsmom import TsmomParams
from tests.e2e.synth import FakeBroker, exchange_symbol, make_ohlcv

SYMBOLS = ["BTC_USDT_USDT", "ETH_USDT_USDT", "SOL_USDT_USDT"]


def _params():
    return TsmomParams(
        lookback=168, vol_window=168, target_vol=0.20, max_leverage=1.0, rebalance=24
    )


def _majors():
    return {
        s: make_ohlcv(
            2200, start=20_000.0 + i * 1000, trend=0.0004 + 0.0001 * i, vol=0.007, seed=10 + i
        )
        for i, s in enumerate(SYMBOLS)
    }


def test_each_sizing_mode_yields_finite_book():
    data = _majors()
    books = {}
    for mode in ("equal", "risk-parity", "mvo"):
        trader = TsmomTrader(
            FakeBroker(10_000.0),
            execute=False,
            sizing_mode=mode,
            params=_params(),
            weight_window=720,
        )
        book = trader.target_book(data, 10_000.0)
        assert set(book) == {exchange_symbol(s) for s in SYMBOLS}
        assert all(np.isfinite(v) for v in book.values()), f"{mode}: non-finite target"
        assert any(abs(v) > 1e-9 for v in book.values()), f"{mode}: produced an all-flat book"
        books[mode] = book

    # The sizing mode re-weights *capital* across sleeves but must not change the
    # per-sleeve DIRECTION (that comes from the shared TSMOM signal): all three
    # modes must agree on the sign of each symbol.
    for sym in books["equal"]:
        signs = {np.sign(round(books[m][sym], 8)) for m in books}
        assert len(signs) == 1, f"sizing modes disagree on direction of {sym}: {signs}"


def test_dynamic_risk_overlay_preserves_direction():
    data = _majors()
    plain = TsmomTrader(FakeBroker(10_000.0), execute=False, sizing_mode="equal", params=_params())
    dyn = TsmomTrader(
        FakeBroker(10_000.0),
        execute=False,
        sizing_mode="equal",
        dynamic_risk=True,
        params=_params(),
    )
    book_plain = plain.target_book(data, 10_000.0)
    book_dyn = dyn.target_book(data, 10_000.0)

    # The overlay re-scales gross exposure (it may cut in turbulent regimes or
    # lean in during calm ones) but it must keep every book entry finite and may
    # never flip a sleeve's direction relative to plain sizing.
    assert set(book_dyn) == set(book_plain)
    for sym, v in book_dyn.items():
        assert np.isfinite(v)
        if abs(book_plain[sym]) > 1e-9 and abs(v) > 1e-9:
            assert np.sign(v) == np.sign(book_plain[sym]), f"{sym}: overlay flipped direction"


def test_pre_trade_gate_veto_holds_book_without_flattening(tmp_path):
    """A vetoing pre-trade check (deploy gate no-go) skips the rebalance and
    keeps the current book — distinct from a circuit breaker, which flattens."""
    broker = FakeBroker(10_000.0)
    notifies: list = []
    veto = {"on": False}

    daemon = TsmomDaemon(
        broker,
        data_provider=lambda: {"BTC_USDT_USDT": make_ohlcv(800, trend=0.0008, vol=0.004, seed=2)},
        symbols=["BTC_USDT_USDT"],
        params=_params(),
        execute=True,
        state_path=tmp_path / "state.json",
        kill_switch_path=tmp_path / "k.kill",
        heartbeat_path=tmp_path / "hb.json",
        pre_trade_check=lambda data: (False, "deploy gate: FAIL") if veto["on"] else (True, ""),
        notify=lambda msg, level="info", **kw: notifies.append((level, msg)),
        now_fn=lambda: datetime(2026, 5, 31, tzinfo=timezone.utc),
        install_signals=False,
    )

    # First cycle: gate open → book opens.
    daemon.rebalance_once()
    ex = exchange_symbol("BTC_USDT_USDT")
    held = daemon.book.positions.get(ex, 0.0)
    assert abs(held) > 0
    closes_before = len(broker.closes)

    # Second cycle: gate vetoes → rebalance skipped, book unchanged, no flatten.
    veto["on"] = True
    result = daemon.rebalance_once()
    assert result["executed"] is False
    assert "veto" in result["reason"].lower()
    assert daemon.book.positions.get(ex, 0.0) == held  # held, not flattened
    assert len(broker.closes) == closes_before  # nothing closed
    assert any("vetoed" in m.lower() for _, m in notifies)
