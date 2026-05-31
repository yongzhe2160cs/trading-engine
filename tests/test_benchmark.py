"""
Tests for analysis/benchmark.py — the multi-seed harness and report card.
"""
import pytest
from dataclasses import replace

from config.settings import STRATEGY
import analysis.benchmark as benchmark_module
from analysis.benchmark import benchmark, report_card, _GENERATORS, _num, _seeds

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


@pytest.mark.parametrize("values", [[], range(101), [-1], [True], ["1"]])
def test_rejects_invalid_seed_fanout(values):
    with pytest.raises(ValueError, match="seeds"):
        _seeds(values)


def test_benchmark_rejects_invalid_days_before_generation():
    with pytest.raises(ValueError, match="days"):
        benchmark(seeds=[1], days=3651, verbose=False)


def test_report_card_materializes_seed_iterator_once(monkeypatch):
    calls = []

    def fake_benchmark(**kwargs):
        calls.append(kwargs["seeds"])
        return {"error": "stop"}

    monkeypatch.setattr(benchmark_module, "benchmark", fake_benchmark)
    report_card(seeds=(value for value in [1, 2]), days=1)
    assert calls == [(1, 2)] * 4
