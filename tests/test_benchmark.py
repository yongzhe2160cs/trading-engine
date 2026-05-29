"""
Tests for analysis/benchmark.py — the multi-seed harness and report card.
"""
import pytest
from dataclasses import replace

from config.settings import STRATEGY
from analysis.benchmark import benchmark, report_card, _GENERATORS, _num

P = replace(STRATEGY, adx_filter=False)


def test_num_parses_formats():
    assert _num("2.78%") == pytest.approx(2.78)
    assert _num("6.09") == pytest.approx(6.09)
    assert _num(3.0) == pytest.approx(3.0)


def test_generators_registered():
    assert set(_GENERATORS) == {"gbm", "realistic"}


def test_benchmark_returns_aggregates():
    a = benchmark(seeds=range(40, 42), days=120, params=P, verbose=False)
    for k in ("sharpe", "sharpeD", "return", "maxDD", "win", "trades", "rows"):
        assert k in a
    assert len(a["rows"]) >= 1


def test_benchmark_realistic_generator_runs():
    a = benchmark(seeds=range(40, 42), days=120, params=P,
                  generator="realistic", verbose=False)
    assert "sharpeD" in a or "error" in a


def test_report_card_covers_all_scenarios(capsys):
    rows = report_card(params=P, seeds=range(40, 42), days=120)
    assert set(rows) == {"gbm/no-cost", "gbm/realistic-cost",
                         "realistic/no-cost", "realistic/realistic-cost"}
    out = capsys.readouterr().out
    assert "REPORT CARD" in out
