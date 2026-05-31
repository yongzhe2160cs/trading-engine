"""Tests for cpcv_paths() and format_cpcv_report() in analysis/significance.py.

Covers invariants from the NOTE at the bottom of significance.py:
- n_paths == k*C(N,k)//N (path-count formula)
- Strongly positive series: PBO == 0.0
- Strongly negative series: PBO == 1.0
- Zero-mean series: PBO ≈ 0.5
- Purge/embargo built-in assertion fires on violation
- format_cpcv_report contains "CPCV" and N/k parameters
"""

from __future__ import annotations

import math
import pytest
import numpy as np

from analysis.significance import cpcv_paths, format_cpcv_report


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _pos_returns(n: int = 240, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(0.01, 0.003, n)   # mean >> std → Sharpe >> 0


def _zero_returns(n: int = 300, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(0.0, 0.02, n)     # mean ≈ 0


def _neg_returns(n: int = 240, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(-0.01, 0.003, n)  # mean << 0 → Sharpe << 0


# ---------------------------------------------------------------------------
# Path-count formula
# ---------------------------------------------------------------------------

class TestPathCount:
    @pytest.mark.parametrize("N,k", [
        (6, 2),   # C(6,2)=15, φ=2*15//6=5
        (4, 2),   # C(4,2)=6,  φ=2*6//4=3
        (6, 3),   # C(6,3)=20, φ=3*20//6=10
        (8, 2),   # C(8,2)=28, φ=2*28//8=7
    ])
    def test_path_count_matches_formula(self, N, k):
        phi_expected = k * math.comb(N, k) // N
        r = cpcv_paths(_pos_returns(N * 40), n_groups=N, n_test=k)
        assert r["n_paths"] == phi_expected
        assert r["path_count_formula"] == phi_expected

    def test_default_n6_k2(self):
        r = cpcv_paths(_pos_returns(240))
        assert r["n_paths"] == 5
        assert r["n_splits"] == 15

    def test_n3_k1(self):
        # C(3,1)=3, φ=1*3//3=1
        r = cpcv_paths(_pos_returns(120), n_groups=3, n_test=1)
        assert r["n_paths"] == 1
        assert r["n_splits"] == 3


# ---------------------------------------------------------------------------
# Statistical properties
# ---------------------------------------------------------------------------

class TestStatisticalProperties:
    def test_strongly_positive_pbo_is_zero(self):
        r = cpcv_paths(_pos_returns(300, seed=7), n_groups=6, n_test=2)
        # Every path has high positive Sharpe
        assert r["pbo"] == pytest.approx(0.0)

    def test_strongly_negative_pbo_is_one(self):
        r = cpcv_paths(_neg_returns(300, seed=7), n_groups=6, n_test=2)
        assert r["pbo"] == pytest.approx(1.0)

    def test_zero_mean_pbo_near_half(self):
        pbos = []
        for seed in range(5):
            r = cpcv_paths(_zero_returns(600, seed=seed), n_groups=6, n_test=2)
            pbos.append(r["pbo"])
        # Mean PBO over multiple seeds should be in [0.1, 0.9]
        assert 0.1 <= float(np.mean(pbos)) <= 0.9

    def test_ci_ordering(self):
        r = cpcv_paths(_pos_returns(300))
        assert r["ci_low"] <= r["median_sharpe"] <= r["ci_high"]

    def test_all_path_sharpes_finite_for_good_series(self):
        r = cpcv_paths(_pos_returns(300))
        assert all(math.isfinite(s) for s in r["path_sharpes"])


# ---------------------------------------------------------------------------
# Purge / embargo
# ---------------------------------------------------------------------------

class TestPurgeEmbargo:
    def test_zero_horizon_no_error(self):
        r = cpcv_paths(_pos_returns(240), n_groups=6, n_test=2, horizon=0, embargo=0)
        assert r["n_paths"] == 5

    def test_large_horizon_no_error(self):
        r = cpcv_paths(_pos_returns(300), n_groups=6, n_test=2, horizon=10, embargo=5)
        assert r["n_paths"] == 5

    def test_horizon_and_embargo_recorded(self):
        r = cpcv_paths(_pos_returns(240), n_groups=6, n_test=2, horizon=7, embargo=3)
        assert r["horizon"] == 7
        assert r["embargo"] == 3


# ---------------------------------------------------------------------------
# Output structure
# ---------------------------------------------------------------------------

class TestOutputStructure:
    def test_all_keys_present(self):
        r = cpcv_paths(_pos_returns(240))
        for key in [
            "path_sharpes", "n_paths", "n_splits", "n_groups", "n_test",
            "pbo", "ci_low", "ci_high", "median_sharpe",
            "horizon", "embargo", "path_count_formula",
        ]:
            assert key in r, f"Missing key: {key}"

    def test_path_sharpes_length_matches_n_paths(self):
        r = cpcv_paths(_pos_returns(240))
        assert len(r["path_sharpes"]) == r["n_paths"]

    def test_n_splits_matches_comb(self):
        r = cpcv_paths(_pos_returns(240), n_groups=6, n_test=2)
        assert r["n_splits"] == math.comb(6, 2)


# ---------------------------------------------------------------------------
# Validation errors
# ---------------------------------------------------------------------------

class TestValidation:
    def test_n_groups_too_small(self):
        with pytest.raises(ValueError, match="n_groups"):
            cpcv_paths(_pos_returns(100), n_groups=2)

    def test_n_test_zero(self):
        with pytest.raises(ValueError, match="n_test"):
            cpcv_paths(_pos_returns(100), n_groups=6, n_test=0)

    def test_n_test_equals_n_groups(self):
        with pytest.raises(ValueError, match="n_test"):
            cpcv_paths(_pos_returns(100), n_groups=6, n_test=6)

    def test_not_enough_bars(self):
        with pytest.raises(ValueError, match="not enough bars"):
            cpcv_paths(np.array([0.1, 0.2]), n_groups=6, n_test=2)

    def test_negative_horizon_raises(self):
        with pytest.raises(ValueError):
            cpcv_paths(_pos_returns(200), horizon=-1)

    def test_negative_embargo_raises(self):
        with pytest.raises(ValueError):
            cpcv_paths(_pos_returns(200), embargo=-1)


# ---------------------------------------------------------------------------
# format_cpcv_report
# ---------------------------------------------------------------------------

class TestFormatReport:
    def test_contains_cpcv(self):
        r = cpcv_paths(_pos_returns(240))
        s = format_cpcv_report(r, label="test")
        assert "CPCV" in s

    def test_contains_n_and_k(self):
        r = cpcv_paths(_pos_returns(240), n_groups=6, n_test=2)
        s = format_cpcv_report(r)
        assert "N=6" in s
        assert "k=2" in s

    def test_contains_pbo(self):
        r = cpcv_paths(_pos_returns(240))
        s = format_cpcv_report(r)
        assert "PBO" in s

    def test_label_included(self):
        r = cpcv_paths(_pos_returns(240))
        s = format_cpcv_report(r, label="my_strategy")
        assert "my_strategy" in s
