"""
Tests for analysis.significance — return-level significance tests.

Covers: Newey-West HAC standard error (reduces to IID at lag 0; inflates under
positive autocorrelation), the mean t-stat, the normal p-value, annualised
Sharpe, and the stationary-bootstrap Sharpe CI (reproducibility, coverage of the
point estimate, and correct sign behaviour on signal vs noise).
"""
import math
import argparse

import numpy as np
import pytest

from analysis.significance import (
    nw_auto_lags,
    newey_west_se_mean,
    newey_west_se_slope,
    mean_tstat,
    normal_two_sided_p,
    annualised_sharpe,
    stationary_bootstrap_indices,
    bootstrap_sharpe_ci,
    bootstrap_count_arg,
    significance_report,
)


# ── Newey-West SE ────────────────────────────────────────────────────────────

def test_nw_se_lag0_equals_iid_se():
    rng = np.random.default_rng(0)
    x = rng.normal(0.0, 1.0, 500)
    iid = x.std(ddof=0) / math.sqrt(len(x))
    assert newey_west_se_mean(x, lags=0) == pytest.approx(iid, rel=1e-12)


def test_nw_se_inflates_under_positive_autocorrelation():
    # AR(1) with phi>0 has positive serial correlation → HAC SE must exceed the
    # naive IID SE (which wrongly assumes independence).
    rng = np.random.default_rng(1)
    n = 4000
    phi = 0.6
    e = rng.normal(0, 1, n)
    x = np.empty(n)
    x[0] = e[0]
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    iid = x.std(ddof=0) / math.sqrt(n)
    hac = newey_west_se_mean(x)  # auto lags
    assert hac > iid * 1.3  # materially larger


def test_nw_auto_lags_grows_with_n():
    assert nw_auto_lags(100) <= nw_auto_lags(10_000)
    assert nw_auto_lags(1) == 0


def test_nw_se_nan_on_too_short():
    assert math.isnan(newey_west_se_mean([0.1]))


# ── mean t-stat & p-value ────────────────────────────────────────────────────

def test_mean_tstat_sign_and_magnitude_on_clean_signal():
    rng = np.random.default_rng(2)
    x = 0.5 + rng.normal(0, 1, 1000)  # mean ~0.5, big t
    t = mean_tstat(x)
    assert t > 5


def test_mean_tstat_near_zero_for_zero_mean_noise():
    rng = np.random.default_rng(3)
    x = rng.normal(0, 1, 5000)
    assert abs(mean_tstat(x)) < 3  # almost surely insignificant


def test_normal_two_sided_p_known_points():
    assert normal_two_sided_p(0.0) == pytest.approx(1.0)
    assert normal_two_sided_p(1.959963985) == pytest.approx(0.05, abs=1e-3)
    assert normal_two_sided_p(2.575829304) == pytest.approx(0.01, abs=1e-3)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), True, None])
def test_normal_two_sided_p_rejects_invalid_values(value):
    with pytest.raises(ValueError, match="finite"):
        normal_two_sided_p(value)


# ── annualised Sharpe & the t = SR*sqrt(years) identity ──────────────────────

def test_annualised_sharpe_matches_manual():
    rng = np.random.default_rng(4)
    x = rng.normal(0.001, 0.01, 1000)
    ppy = 365
    expected = x.mean() / x.std(ddof=0) * math.sqrt(ppy)
    assert annualised_sharpe(x, ppy) == pytest.approx(expected, rel=1e-12)


def test_sharpe_times_sqrt_years_equals_iid_tstat():
    # Under IID (lag 0), t_mean = Sharpe_ann * sqrt(years). Verify the identity.
    rng = np.random.default_rng(5)
    n, ppy = 2000, 365
    x = rng.normal(0.0005, 0.01, n)
    sr = annualised_sharpe(x, ppy)
    t0 = x.mean() / newey_west_se_mean(x, lags=0)
    years = n / ppy
    assert t0 == pytest.approx(sr * math.sqrt(years), rel=1e-9)


def test_annualised_sharpe_zero_on_flat():
    assert annualised_sharpe([0.0, 0.0, 0.0, 0.0], 365) == 0.0


# ── stationary bootstrap ─────────────────────────────────────────────────────

def test_bootstrap_indices_length_and_range():
    rng = np.random.default_rng(6)
    idx = stationary_bootstrap_indices(500, avg_block=10, rng=rng)
    assert len(idx) == 500
    assert idx.min() >= 0 and idx.max() < 500


def test_bootstrap_ci_reproducible_with_seed():
    rng = np.random.default_rng(7)
    x = rng.normal(0.001, 0.01, 1500)
    a = bootstrap_sharpe_ci(x, 365, n_boot=300, seed=42)
    b = bootstrap_sharpe_ci(x, 365, n_boot=300, seed=42)
    assert a == b


def test_bootstrap_ci_brackets_point_estimate():
    rng = np.random.default_rng(8)
    x = rng.normal(0.0008, 0.01, 2000)
    r = bootstrap_sharpe_ci(x, 365, n_boot=500, seed=1)
    assert r["ci_low"] <= r["sharpe"] <= r["ci_high"]
    assert 0.0 <= r["p_sharpe_le_0"] <= 1.0


def test_bootstrap_strong_signal_low_p_le_0():
    rng = np.random.default_rng(9)
    x = rng.normal(0.002, 0.008, 2000)  # strongly positive
    r = bootstrap_sharpe_ci(x, 365, n_boot=500, seed=2)
    assert r["p_sharpe_le_0"] < 0.05
    assert r["ci_low"] > 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"periods_per_year": 0},
        {"periods_per_year": np.inf},
        {"n_boot": 0},
        {"n_boot": 100_001},
        {"alpha": 0},
        {"avg_block": np.inf},
    ],
)
def test_bootstrap_rejects_invalid_workloads(kwargs):
    with pytest.raises(ValueError):
        bootstrap_sharpe_ci([0.1, 0.2, 0.3], **kwargs)


def test_stationary_bootstrap_caps_large_generated_block():
    class Rng:
        def integers(self, low, high):
            return 0

        def geometric(self, p):
            return 10**9

    idx = stationary_bootstrap_indices(5, avg_block=10**9, rng=Rng())
    assert idx.tolist() == [0, 1, 2, 3, 4]


def test_statistical_workloads_reject_boolean_integers():
    rng = np.random.default_rng(1)
    with pytest.raises(ValueError, match="n must"):
        stationary_bootstrap_indices(True, avg_block=2, rng=rng)
    with pytest.raises(ValueError, match="n_boot"):
        bootstrap_sharpe_ci([0.1, 0.2, 0.3], 365, n_boot=True)
    with pytest.raises(ValueError, match="lags"):
        newey_west_se_mean([0.1, 0.2, 0.3], lags=True)
    with pytest.raises(ValueError, match="lags"):
        newey_west_se_slope(range(10), range(10), lags=True)


def test_bootstrap_count_arg_rejects_oversized_workload():
    with pytest.raises(argparse.ArgumentTypeError, match="n_boot"):
        bootstrap_count_arg("100001")


# ── full report ──────────────────────────────────────────────────────────────

def test_significance_report_keys_and_flag():
    rng = np.random.default_rng(10)
    x = rng.normal(0.0015, 0.01, 1500)
    rep = significance_report(x, 365, label="signal", n_boot=300, seed=0)
    for k in ["n_obs", "years", "sharpe_ann", "nw_t", "nw_p",
              "boot_ci_low", "boot_ci_high", "boot_p_sharpe_le_0",
              "significant_5pct"]:
        assert k in rep
    assert rep["significant_5pct"] in (True, False)


def test_significance_report_noise_not_significant():
    rng = np.random.default_rng(11)
    x = rng.normal(0.0, 0.01, 2000)  # zero-mean noise
    rep = significance_report(x, 365, label="noise", n_boot=300, seed=0)
    assert rep["significant_5pct"] is False


# ── HAC predictive-regression slope ──────────────────────────────────────────

def test_nw_slope_recovers_known_coefficient():
    # y = 2 + 1.5 x + noise → slope estimate ~1.5, highly significant.
    rng = np.random.default_rng(20)
    x = rng.normal(0, 1, 2000)
    y = 2.0 + 1.5 * x + rng.normal(0, 1, 2000)
    r = newey_west_se_slope(x, y)
    assert r["slope"] == pytest.approx(1.5, abs=0.1)
    assert abs(r["t"]) > 10
    assert r["p"] < 1e-6
    assert 0.0 <= r["r2"] <= 1.0


def test_nw_slope_zero_for_unrelated_series():
    rng = np.random.default_rng(21)
    x = rng.normal(0, 1, 3000)
    y = rng.normal(0, 1, 3000)  # independent of x
    r = newey_west_se_slope(x, y)
    assert abs(r["t"]) < 3  # almost surely insignificant


def test_nw_slope_hac_widens_se_under_autocorrelated_residuals():
    # The slope's HAC correction bites when the regression *scores* x_t*u_t are
    # serially correlated — i.e. BOTH the regressor and the residual are
    # autocorrelated and INDEPENDENT (so x does not span u and the residual stays
    # autocorrelated). Build independent AR(1) x and AR(1) u, y = 0.2 x + u.
    rng = np.random.default_rng(22)
    n, phi = 4000, 0.7

    def ar1(seed):
        r = np.random.default_rng(seed)
        a = np.empty(n); a[0] = r.normal()
        for t in range(1, n):
            a[t] = phi * a[t - 1] + r.normal(0, 1)
        return a

    x = ar1(101)
    u = ar1(202)                      # residual: autocorrelated, independent of x
    y = 0.2 * x + u
    hac = newey_west_se_slope(x, y)          # auto lags
    ols = newey_west_se_slope(x, y, lags=0)  # IID
    assert hac["se"] > ols["se"]
    assert abs(hac["t"]) < abs(ols["t"])


def test_nw_slope_degenerate_inputs():
    r = newey_west_se_slope([1.0, 1.0, 1.0, 1.0, 1.0], [1.0, 2.0, 3.0, 4.0, 5.0])
    assert r["t"] == 0.0 and r["slope"] == 0.0  # zero-variance regressor
    short = newey_west_se_slope([1.0, 2.0], [1.0, 2.0])
    assert short["t"] == 0.0  # too few points
