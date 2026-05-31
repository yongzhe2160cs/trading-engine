"""Tests for the edge-gate significance verdict (pure stats, no backtest)."""
import argparse

import pytest

from analysis.edge_gate import fold_count_arg, validate_folds, verdict_from_sharpes


class TestVerdict:
    def test_insufficient_when_too_few_folds(self):
        assert verdict_from_sharpes([]).get("verdict") == "INSUFFICIENT"
        assert verdict_from_sharpes([0.5]).get("verdict") == "INSUFFICIENT"

    def test_fail_on_negative_mean(self):
        r = verdict_from_sharpes([-1.0, -0.5, -0.8, -0.2])
        assert r["verdict"] == "FAIL"
        assert r["mean"] < 0

    def test_fail_on_high_variance_even_if_mean_positive(self):
        # Mean clearly positive but huge fold-to-fold variance → not significant.
        r = verdict_from_sharpes([2.0, -1.8, 1.9, -1.5, 1.7])
        assert r["mean"] > 0
        assert r["verdict"] == "FAIL"

    def test_pass_on_consistent_positive_edge(self):
        # Tight, consistently-positive Sharpes → high t-ratio → PASS.
        r = verdict_from_sharpes([0.9, 1.0, 0.95, 1.05, 0.92])
        assert r["verdict"] == "PASS"
        assert r["t"] >= 2.0

    def test_real_data_shape_fails(self):
        # The actual rolling-WFO SOL numbers from real data — best symbol,
        # still not significant (the result the project must not ignore).
        r = verdict_from_sharpes([0.89, -0.27, 1.49, 0.35, -1.36, 0.82])
        assert r["verdict"] == "FAIL"

    def test_rejects_non_finite_sharpes(self):
        with pytest.raises(ValueError, match="finite"):
            verdict_from_sharpes([1.0, float("nan")])


@pytest.mark.parametrize("folds", [0, 1, 53, 2.5])
def test_validate_folds_rejects_invalid_values(folds):
    with pytest.raises(ValueError, match="folds"):
        validate_folds(folds)


def test_fold_count_arg_returns_argparse_error():
    with pytest.raises(argparse.ArgumentTypeError, match="folds"):
        fold_count_arg("0")
