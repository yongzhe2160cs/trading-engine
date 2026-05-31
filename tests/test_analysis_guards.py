"""Edge-guard coverage for analysis/montecarlo.py and analysis/reopt.py — the
non-positive-equity guard, the return_samples branch, the report error
passthrough, and reopt's empty-book + new-only-param-key guards."""

from __future__ import annotations

import numpy as np
import pytest

from analysis.montecarlo import bootstrap, format_report
from analysis.reopt import book_last_timestamp, param_drift
from backtest.engine import run_backtest
from config.settings import StrategyParams
from data.synthetic import make_gbm_series


def _result_with_trades():
    raw = make_gbm_series(days=365, seed=7)
    return run_backtest(raw, "X", params=StrategyParams(adx_filter=False))


# ── montecarlo.bootstrap ─────────────────────────────────────────────────────


def test_bootstrap_non_positive_equity_errors():
    r = _result_with_trades()
    assert bootstrap(r, initial_equity=-1.0) == {"error": "non-positive initial equity"}


def test_bootstrap_return_samples_attaches_raw_arrays():
    r = _result_with_trades()
    out = bootstrap(r, n_sims=100, seed=0, return_samples=True)
    assert "samples" in out
    for k in ("returns", "max_dds", "sharpes"):
        assert isinstance(out["samples"][k], np.ndarray)
        assert len(out["samples"][k]) == 100


def test_bootstrap_no_trades_errors():
    class _Empty:
        trades: list = []

    assert bootstrap(_Empty()) == {"error": "no trades to bootstrap"}


# ── montecarlo.format_report ─────────────────────────────────────────────────


def test_format_report_passes_through_error():
    assert format_report({"error": "no trades"}) == "Monte Carlo: no trades"


def test_format_report_renders_summary_block():
    out = bootstrap(_result_with_trades(), n_sims=100, seed=0)
    text = format_report(out)
    assert "Monte Carlo bootstrap" in text


# ── reopt guards ─────────────────────────────────────────────────────────────


def test_book_last_timestamp_empty_raises():
    with pytest.raises(ValueError, match="no data"):
        book_last_timestamp({})


def test_param_drift_skips_new_only_keys_and_flags_large_move():
    d = param_drift({"lookback": 720.0}, {"lookback": 1080.0, "extra": 5}, threshold=0.20)
    assert "extra" not in d["changes"]  # present in new but not old → skipped
    assert d["changes"]["lookback"]["pct_change"] == pytest.approx(0.5)
    assert d["flagged"] is True  # 50% move > 20% threshold


def test_param_drift_not_flagged_for_small_move():
    d = param_drift({"lookback": 720.0}, {"lookback": 760.0}, threshold=0.20)
    assert d["flagged"] is False  # ~5.6% < 20%


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
