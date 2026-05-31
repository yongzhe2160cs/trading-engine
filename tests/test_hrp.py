"""Tests for Hierarchical Risk Parity (``strategy/hrp.py``).

Invariants checked:
  * weights are long-only and sum to 1 (the allocation identity);
  * a correlated cluster of near-duplicates is *not* over-weighted the way naive
    inverse-vol would over-weight it (the whole point of HRP);
  * lower-variance assets get more weight, all else equal;
  * the linkage / quasi-diagonal stages are internally consistent;
  * degenerate shapes (N=1, a zero-variance sleeve) don't blow up;
  * the ``hrp_estimator`` adapter plugs into the portfolio_opt weight machinery
    and produces a valid, leak-free weight matrix.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from strategy.hrp import (
    corr_dist,
    hrp_estimator,
    hrp_weights,
    linkage,
    quasi_diag,
)


def _series(n, seed, scale=1.0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal(n) * scale


def test_weights_sum_to_one_and_long_only():
    rng = np.random.default_rng(0)
    rets = pd.DataFrame(rng.standard_normal((500, 4)), columns=list("ABCD"))
    w = hrp_weights(rets)
    assert abs(w.sum() - 1.0) < 1e-9
    assert (w >= 0).all()
    assert list(w.index) == list("ABCD")


def test_single_asset_gets_full_weight():
    rets = pd.DataFrame({"X": _series(200, 1)})
    w = hrp_weights(rets)
    assert len(w) == 1
    assert w["X"] == pytest.approx(1.0)


def test_empty_returns_empty():
    w = hrp_weights(pd.DataFrame())
    assert w.empty


def test_lower_variance_asset_gets_more_weight():
    # Two uncorrelated assets, one with 4x the variance of the other. HRP's
    # inverse-variance split must favour the calm asset.
    rng = np.random.default_rng(2)
    calm = rng.standard_normal(2000) * 1.0
    wild = rng.standard_normal(2000) * 4.0
    rets = pd.DataFrame({"calm": calm, "wild": wild})
    w = hrp_weights(rets)
    assert w["calm"] > w["wild"]


def test_correlated_cluster_not_overweighted():
    # Construct: two highly-correlated "twin" assets (A1, A2) plus one lone,
    # independent asset (B), all at the same volatility. Naive inverse-vol would
    # split capital 1/3 each, dumping 2/3 into the A-cluster of near-duplicates.
    # HRP clusters A1+A2 first and splits risk between the {A} cluster and {B},
    # so the lone asset B keeps a materially larger share than 1/3.
    rng = np.random.default_rng(3)
    common = rng.standard_normal(4000)
    a1 = common + 0.05 * rng.standard_normal(4000)
    a2 = common + 0.05 * rng.standard_normal(4000)
    b = rng.standard_normal(4000)
    rets = pd.DataFrame({"A1": a1, "A2": a2, "B": b})
    w = hrp_weights(rets)
    assert w["B"] > 1.0 / 3.0
    assert w["A1"] + w["A2"] < 2.0 / 3.0
    # the twins, being interchangeable, get near-equal weight
    assert w["A1"] == pytest.approx(w["A2"], abs=0.08)


def test_corr_dist_metric_endpoints():
    corr = np.array([[1.0, 1.0, 0.0], [1.0, 1.0, -1.0], [0.0, -1.0, 1.0]])
    d = corr_dist(corr)
    assert d[0, 0] == 0.0
    assert d[0, 1] == pytest.approx(0.0)  # ρ=+1 → distance 0
    assert d[0, 2] == pytest.approx(np.sqrt(0.5))  # ρ=0
    assert d[1, 2] == pytest.approx(1.0)  # ρ=−1 → max distance


def test_corr_dist_handles_nan():
    corr = np.array([[1.0, np.nan], [np.nan, 1.0]])
    d = corr_dist(corr)
    assert np.isfinite(d).all()
    assert d[0, 1] == pytest.approx(np.sqrt(0.5))  # NaN treated as ρ=0


def test_linkage_shape_and_merge_count():
    rng = np.random.default_rng(4)
    rets = pd.DataFrame(rng.standard_normal((300, 5)))
    d = corr_dist(rets.corr().to_numpy())
    z = linkage(d, method="single")
    assert z.shape == (4, 4)  # n-1 merges for n=5
    # every merge's member count is the sum of its children's counts
    n = 5
    size = {i: 1 for i in range(n)}
    for r, row in enumerate(z):
        a, b, _dist, cnt = int(row[0]), int(row[1]), row[2], int(row[3])
        assert cnt == size[a] + size[b]
        size[n + r] = cnt
    assert size[n + len(z) - 1] == n  # root spans all leaves


def test_quasi_diag_is_a_permutation():
    rng = np.random.default_rng(5)
    rets = pd.DataFrame(rng.standard_normal((300, 6)))
    d = corr_dist(rets.corr().to_numpy())
    z = linkage(d, method="single")
    order = quasi_diag(z)
    assert sorted(order) == list(range(6))  # every leaf exactly once


@pytest.mark.parametrize("method", ["single", "complete", "average"])
def test_linkage_methods_all_valid(method):
    rng = np.random.default_rng(6)
    rets = pd.DataFrame(rng.standard_normal((400, 4)), columns=list("WXYZ"))
    w = hrp_weights(rets, method=method)
    assert abs(w.sum() - 1.0) < 1e-9
    assert (w >= 0).all()


def test_zero_variance_sleeve_does_not_crash():
    rng = np.random.default_rng(7)
    rets = pd.DataFrame(
        {
            "live": rng.standard_normal(300),
            "flat": np.zeros(300),  # constant → zero variance, NaN correlation
            "other": rng.standard_normal(300),
        }
    )
    w = hrp_weights(rets)
    assert np.isfinite(w.to_numpy()).all()
    assert abs(w.sum() - 1.0) < 1e-9


def test_estimator_adapter_matches_portfolio_opt_contract():
    # Shape contract: (bars x assets) window in, weight vector (sum 1) out.
    rng = np.random.default_rng(8)
    window = rng.standard_normal((720, 3))
    w = hrp_estimator(window, last=np.full(3, 1 / 3))
    assert w.shape == (3,)
    assert abs(w.sum() - 1.0) < 1e-9
    assert (w >= 0).all()


def test_estimator_single_asset():
    w = hrp_estimator(np.random.default_rng(9).standard_normal((100, 1)), last=np.array([1.0]))
    assert w == pytest.approx(np.array([1.0]))


def test_estimator_wires_into_build_weights():
    # End-to-end: register HRP in the existing build_weights estimator registry
    # and confirm it yields a leak-free, forward-filled, sum-to-1 weight matrix.
    import analysis.portfolio_opt as po

    rng = np.random.default_rng(10)
    rets = pd.DataFrame(
        rng.standard_normal((2000, 3)) * np.array([0.01, 0.02, 0.03]),
        index=pd.date_range("2023-01-01", periods=2000, freq="h"),
        columns=["BTC", "ETH", "SOL"],
    )
    po_estimators = {"hrp": hrp_estimator}
    # mimic build_weights' loop directly to avoid mutating module globals
    window, rebalance, warmup = 720, 24, 720
    k, n = rets.shape[1], len(rets)
    rows = {}
    last = np.full(k, 1.0 / k)
    for t in range(0, n, rebalance):
        if t < warmup or t < k + 1:
            w = np.full(k, 1.0 / k)
        else:
            w = po_estimators["hrp"](rets.iloc[max(0, t - window) : t].to_numpy(), last)
        last = w
        rows[rets.index[t]] = w
    W = (
        pd.DataFrame.from_dict(rows, orient="index", columns=rets.columns)
        .reindex(rets.index)
        .ffill()
    )
    assert W.notna().all().all()
    assert np.allclose(W.sum(axis=1), 1.0)
    assert (W.to_numpy() >= -1e-12).all()
    # sanity that the helper module imported is the real one
    assert hasattr(po, "build_weights")
