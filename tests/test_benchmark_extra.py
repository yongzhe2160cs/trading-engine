"""Coverage for analysis/benchmark.py — the metric parser, the multi-seed
benchmark aggregator (incl. its verbose print + no-trades guard), and the
report_card scenario grid."""

from __future__ import annotations

import math

from analysis.benchmark import _num, benchmark, report_card
from config.settings import StrategyParams

ACTIVE = StrategyParams(adx_filter=False)
BLOCK_ALL = StrategyParams(adx_filter=True, adx_threshold=100.0)  # no entry ever fires


# ── _num ─────────────────────────────────────────────────────────────────────


def test_num_parses_formatted_and_numeric_values():
    assert _num("2.78%") == 2.78
    assert _num("6.09") == 6.09
    assert _num(5) == 5.0
    assert _num(3.5) == 3.5
    assert math.isinf(_num("∞"))


# ── benchmark ────────────────────────────────────────────────────────────────


def test_benchmark_aggregates_over_seeds_verbose():
    agg = benchmark(seeds=range(2), days=150, params=ACTIVE, verbose=True)
    assert "error" not in agg
    for k in ("sharpe", "sharpeD", "return", "maxDD", "win", "trades", "fees", "rows"):
        assert k in agg
    assert len(agg["rows"]) >= 1


def test_benchmark_no_trades_returns_error():
    agg = benchmark(seeds=range(2), days=150, params=BLOCK_ALL, verbose=False)
    assert agg == {"error": "no trades on any seed"}


# ── report_card ──────────────────────────────────────────────────────────────


def test_report_card_runs_scenario_grid():
    rows = report_card(params=ACTIVE, seeds=range(1), days=150)
    # 2 generators × {no-cost, realistic-cost}
    assert set(rows) == {
        "gbm/no-cost",
        "gbm/realistic-cost",
        "realistic/no-cost",
        "realistic/realistic-cost",
    }


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__, "-v"]))
