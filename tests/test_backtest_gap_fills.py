"""Gap-fill exit coverage for run_backtest.

When an overnight gap jumps the price straight through a stop, the fill happens
at the (worse) gapped open — not at the stop level — and the trade is flagged
gap_risk. These deterministic scenarios pin both the long (gap-down) and short
(gap-up) stop-gap paths via a stubbed signal frame + identity indicators.
Complements test_backtest_engine.py's non-gap exit-branch tests.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backtest.engine import RealismParams
from config.settings import StrategyParams

_P = StrategyParams(adx_filter=False, trail_enable=False, partial_tp_enable=False, cooldown_bars=0)
_GAP = RealismParams(gap_detection=True, gap_threshold=0.02)


def _run(monkeypatch, bars, signals):
    import backtest.engine as engine

    n = len(bars["open"])
    idx = pd.date_range("2026-01-01", periods=n, freq="1h", tz="UTC")
    df = pd.DataFrame({**bars, "volume": [1] * n, "atr": [2] * n}, index=idx)
    nan = [np.nan] * (n - 1)
    sig = pd.DataFrame(
        {"signal": signals, "sl_price": [np.nan, *nan], "tp_price": [np.nan, *nan]}, index=idx
    )
    monkeypatch.setattr(engine, "add_indicators", lambda raw, p: raw)
    monkeypatch.setattr(engine, "generate_signals", lambda raw, p: sig)
    return engine.run_backtest(
        df, "X", params=_P, fee_bps=0, maker_bps=0, slippage_bps=0, funding_bps=0, realism=_GAP
    )


def test_long_stop_gap_down(monkeypatch):
    # Long @100, ATR stop ≈96. Bar 2 gaps down to 90 — below the stop — so the
    # fill is the worse gapped open (90), not the stop, and gap_risk is flagged.
    r = _run(
        monkeypatch,
        {
            "open": [100, 100, 90],
            "high": [100, 100, 90],
            "low": [100, 100, 90],
            "close": [100, 100, 90],
        },
        signals=[1, 0, 0],
    )
    assert [t.exit_reason for t in r.trades] == ["sl"]
    t = r.trades[0]
    assert t.side == "long"
    assert t.gap_risk is True
    assert t.exit_price == pytest.approx(90.0)  # filled at the gapped open, worse than the ~96 stop


def test_short_stop_gap_up(monkeypatch):
    # Short @100, ATR stop ≈104. Bar 2 gaps up to 110 — above the stop — so the
    # fill is the worse gapped open (110), and gap_risk is flagged.
    r = _run(
        monkeypatch,
        {
            "open": [100, 100, 110],
            "high": [100, 100, 110],
            "low": [100, 100, 110],
            "close": [100, 100, 110],
        },
        signals=[-1, 0, 0],
    )
    assert [t.exit_reason for t in r.trades] == ["sl"]
    t = r.trades[0]
    assert t.side == "short"
    assert t.gap_risk is True
    assert t.exit_price == pytest.approx(110.0)  # gapped open, worse than the ~104 stop


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
