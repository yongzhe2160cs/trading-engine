"""Coverage for analysis/edge_gate.py's fold logic. test_edge_gate.py tests the
pure verdict_from_sharpes; this adds fold_sharpes (per-fold backtest Sharpes) and
the gate() combiner — the actual cross-validated edge check."""

from __future__ import annotations

from analysis.edge_gate import fold_sharpes, gate
from config.settings import StrategyParams
from data.synthetic import make_gbm_series

P = StrategyParams(adx_filter=False)


def test_fold_sharpes_returns_floats_for_active_folds():
    raw = make_gbm_series(days=730, seed=11)
    sh = fold_sharpes(raw, "BTC", params=P, folds=4)
    assert isinstance(sh, list)
    assert all(isinstance(x, float) for x in sh)
    assert len(sh) >= 1  # 730d with ADX off → folds trade past the min-count


def test_gate_combines_folds_into_verdict():
    raw = make_gbm_series(days=730, seed=11)
    v = gate(raw, "BTC", params=P, folds=4)
    assert v["symbol"] == "BTC"
    assert v["verdict"] in {"PASS", "FAIL", "INSUFFICIENT"}
    assert v["n_folds"] == len(fold_sharpes(raw, "BTC", params=P, folds=4))


def test_gate_insufficient_on_tiny_data():
    # Too few bars per fold → no fold reaches MIN_TRADES_PER_FOLD → INSUFFICIENT.
    raw = make_gbm_series(days=20, seed=3)
    v = gate(raw, "X", params=P, folds=6)
    assert v["verdict"] == "INSUFFICIENT"


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__, "-v"]))
