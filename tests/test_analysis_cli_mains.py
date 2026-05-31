"""Smoke coverage for the print-only analysis CLI mains (signal_funnel,
regime_breakdown). They orchestrate already-tested helpers and print a report;
these tests drive main() end-to-end (data loading stubbed) to catch
import/signature/format-string breakage in the operator entry points."""

from __future__ import annotations

import sys

import analysis.regime_breakdown as rb
import analysis.signal_funnel as sf
from data.synthetic import make_gbm_series


def test_signal_funnel_main_runs(monkeypatch, capsys):
    monkeypatch.setattr(sf, "load_ohlcv_csv", lambda p: make_gbm_series(days=60, seed=4))
    monkeypatch.setattr(sys, "argv", ["signal_funnel", "dummy.csv"])
    sf.main()  # computes the funnel on real indicators and prints; must not raise
    out = capsys.readouterr().out
    assert "funnel" in out.lower()
    assert "ema_cross_up" in out


def test_regime_breakdown_main_runs(monkeypatch, capsys):
    monkeypatch.setattr(
        rb,
        "load_multiple_csv",
        lambda d, s, tf: {"BTC_USDT_USDT": make_gbm_series(days=60, seed=4)},
    )
    # Stub the per-symbol breakdown so no full backtest runs.
    monkeypatch.setattr(
        rb,
        "breakdown",
        lambda df, sym: [
            {"year": 2024, "n": 10, "win%": 55.0, "net_pnl": 12.3, "bh%": 4.5, "sig": ""}
        ],
    )
    monkeypatch.setattr(sys, "argv", ["regime_breakdown"])
    rb.main()  # must not raise
    out = capsys.readouterr().out
    assert "year" in out
    assert "BTC_USDT_USDT" in out


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__, "-v"]))
