"""CLI coverage for analysis/tsmom_gate.main() — the release gate's entry point.

deploy_gate / fold logic are tested elsewhere; this drives main() with stubbed
data loading and a canned gate result so the argument handling, the
missing-SOL guard, the report print, and the 0/1 exit code are exercised without
loading CSVs or running a real 12-fold gate.
"""

from __future__ import annotations

import sys

import analysis.tsmom_gate as tg

_PASS = {
    "book_return_level": {
        "sharpe_ann": 1.5,
        "nw_p": 0.01,
        "boot_ci_low": 0.5,
        "boot_ci_high": 2.5,
        "passes": True,
    },
    "sol_fold": {"t": 3.0, "verdict": "PASS"},
    "passed": True,
}
_FAIL = {
    "book_return_level": {
        "sharpe_ann": -0.5,
        "nw_p": 0.40,
        "boot_ci_low": -1.0,
        "boot_ci_high": 0.2,
        "passes": False,
    },
    "sol_fold": {"t": 0.5, "verdict": "FAIL"},
    "passed": False,
}


def test_main_missing_sol_returns_1(monkeypatch):
    # Fewer than the 3 majors (no SOL) → early bail with exit code 1.
    monkeypatch.setattr(tg, "load_multiple_csv", lambda d, s, tf: {"BTC_USDT_USDT": object()})
    monkeypatch.setattr(sys, "argv", ["tsmom_gate"])
    assert tg.main() == 1


def test_main_pass_returns_0(monkeypatch):
    data = {tg.SOL: 1, "BTC_USDT_USDT": 2, "ETH_USDT_USDT": 3}
    monkeypatch.setattr(tg, "load_multiple_csv", lambda d, s, tf: data)
    monkeypatch.setattr(tg, "deploy_gate", lambda *a, **k: _PASS)
    monkeypatch.setattr(sys, "argv", ["tsmom_gate"])
    assert tg.main() == 0


def test_main_fail_returns_1(monkeypatch):
    data = {tg.SOL: 1, "BTC_USDT_USDT": 2, "ETH_USDT_USDT": 3}
    monkeypatch.setattr(tg, "load_multiple_csv", lambda d, s, tf: data)
    monkeypatch.setattr(tg, "deploy_gate", lambda *a, **k: _FAIL)
    monkeypatch.setattr(sys, "argv", ["tsmom_gate"])
    assert tg.main() == 1


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__, "-v"]))
