"""Unit tests for analysis/portfolio_opt.py's pure weight helpers.

build_weights is tested end-to-end in test_portfolio_opt.py; this pins the
underlying primitives directly — the capped-simplex projection (used by the live
min-variance sizing path) and the equal / inverse-vol scheme functions — so a
regression in the projection math is caught at the source.
"""

from __future__ import annotations

import numpy as np
import pytest

from analysis.portfolio_opt import _equal, _inverse_vol, _project_capped_simplex

# ── _project_capped_simplex ──────────────────────────────────────────────────


def test_projection_sums_to_total_and_within_box():
    rng = np.random.default_rng(0)
    for _ in range(20):
        v = rng.normal(0, 5, 5)
        w = _project_capped_simplex(v, cap=0.5)
        assert w.sum() == pytest.approx(1.0)
        assert (w >= -1e-12).all()
        assert (w <= 0.5 + 1e-12).all()


def test_projection_caps_dominant_weight_and_redistributes():
    # v favours asset 0 overwhelmingly; cap forces it to 0.5 and the remaining
    # 0.5 splits evenly across the two (equal-v) assets.
    w = _project_capped_simplex(np.array([10.0, 0.0, 0.0]), cap=0.5)
    assert w == pytest.approx([0.5, 0.25, 0.25])


def test_projection_raises_infeasible_cap_to_floor():
    # cap=0.1 with k=3 can't reach sum 1, so it's floored to total/k=1/3 →
    # the symmetric input projects to equal weights.
    w = _project_capped_simplex(np.array([1.0, 1.0, 1.0]), cap=0.1)
    assert w == pytest.approx([1 / 3, 1 / 3, 1 / 3])


def test_projection_is_idempotent_on_feasible_point():
    feasible = np.array([0.5, 0.3, 0.2])  # already sums to 1, within cap 0.6
    w = _project_capped_simplex(feasible.copy(), cap=0.6)
    assert w == pytest.approx(feasible)


def test_projection_respects_custom_total():
    w = _project_capped_simplex(np.array([1.0, 0.0, 0.0]), cap=1.0, total=2.0)
    assert w.sum() == pytest.approx(2.0)
    assert (w >= -1e-12).all() and (w <= 1.0 + 1e-12).all()


# ── _equal ───────────────────────────────────────────────────────────────────


def test_equal_is_uniform():
    window = np.ones((100, 4))
    w = _equal(window, None)
    assert w == pytest.approx([0.25, 0.25, 0.25, 0.25])


# ── _inverse_vol ─────────────────────────────────────────────────────────────


def test_inverse_vol_overweights_low_vol_and_sums_to_one():
    rng = np.random.default_rng(1)
    # Column 0 calm, column 1 volatile.
    window = np.column_stack([rng.normal(0, 0.001, 500), rng.normal(0, 0.05, 500)])
    w = _inverse_vol(window, None)
    assert w.sum() == pytest.approx(1.0)
    assert w[0] > w[1]  # the calmer leg carries more weight


def test_inverse_vol_falls_back_to_equal_when_all_vol_zero():
    window = np.ones((50, 3))  # constant columns → zero vol everywhere
    w = _inverse_vol(window, None)
    assert w == pytest.approx([1 / 3, 1 / 3, 1 / 3])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
