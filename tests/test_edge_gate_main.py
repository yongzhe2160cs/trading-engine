"""CLI coverage for analysis/edge_gate.main(). gate()/verdict logic is tested
elsewhere; this drives main() with stubbed data loading + canned gate verdicts so
the no-data guard, the per-symbol report (incl. the INSUFFICIENT reason branch),
and the 0/1 exit contract are exercised without backtests."""

from __future__ import annotations

import sys

import analysis.edge_gate as eg


def test_main_no_data_returns_1(monkeypatch):
    monkeypatch.setattr(eg, "load_multiple_csv", lambda d, s, tf: {})
    monkeypatch.setattr(sys, "argv", ["edge_gate"])
    assert eg.main() == 1


def test_main_any_pass_returns_0(monkeypatch):
    monkeypatch.setattr(eg, "load_multiple_csv", lambda d, s, tf: {"BTC": object()})
    monkeypatch.setattr(
        eg,
        "gate",
        lambda df, sym, **k: {
            "verdict": "PASS",
            "mean": 1.2,
            "std": 0.3,
            "t": 3.0,
            "n_folds": 4,
            "positive": 4,
            "reason": "",
        },
    )
    monkeypatch.setattr(sys, "argv", ["edge_gate"])
    assert eg.main() == 0


def test_main_all_fail_returns_1_and_renders_insufficient_reason(monkeypatch):
    data = {"BTC": object(), "ETH": object()}
    monkeypatch.setattr(eg, "load_multiple_csv", lambda d, s, tf: data)

    def fake_gate(df, sym, **k):
        if sym == "BTC":
            return {
                "verdict": "FAIL",
                "mean": -0.1,
                "std": 0.5,
                "t": -0.2,
                "n_folds": 4,
                "positive": 1,
            }
        return {  # mean=None → main prints the reason instead of the stats line
            "verdict": "INSUFFICIENT",
            "mean": None,
            "reason": "only 1 fold with >= 8 trades",
            "t": None,
            "n_folds": 1,
        }

    monkeypatch.setattr(eg, "gate", fake_gate)
    monkeypatch.setattr(sys, "argv", ["edge_gate"])
    assert eg.main() == 1


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__, "-v"]))
