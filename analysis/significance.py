#!/usr/bin/env python3
"""
Return-level significance tests for a strategy's realised return series.

`analysis.edge_gate` judges edge by the across-fold Sharpe t-ratio (n = #folds,
typically 6–12). That is a deliberately conservative *robustness* check, but it
throws away almost all the data and has very low statistical power — a strategy
can have a genuinely significant return series yet fail the 12-number fold test
purely on fold-to-fold Sharpe variance (exactly the TSMOM "borderline" case).

This module adds the complementary, higher-power read used throughout the
momentum literature: test the **return series itself**.

  * Newey-West (HAC) t-stat on the mean return — corrects the standard error for
    the autocorrelation that overlapping/held positions induce, so it neither
    over- nor under-states significance the way an IID t-test would.
  * Annualised Sharpe with the clean identity t_mean = Sharpe_ann * sqrt(years)
    under IID (the HAC t-stat is the autocorrelation-robust version of it).
  * A stationary-bootstrap (Politis-Romano 1994) confidence interval on the
    annualised Sharpe — distribution-free, and it resamples *blocks* so the
    serial dependence is preserved, unlike a naive IID bootstrap.

Pure stdlib + numpy (no scipy), mirroring edge_gate's dependency-light style.
The normal tail uses math.erfc.
"""
from __future__ import annotations

import argparse
import math

import numpy as np

MAX_BOOTSTRAPS = 100_000


def _clean(returns) -> np.ndarray:
    a = np.asarray(returns, dtype=float).ravel()
    return a[np.isfinite(a)]


def bootstrap_count_arg(value: str) -> int:
    """Argparse adapter for bounded stationary-bootstrap workloads."""
    try:
        parsed = int(value)
    except ValueError as e:
        raise argparse.ArgumentTypeError("n_boot must be an integer") from e
    if not 1 <= parsed <= MAX_BOOTSTRAPS:
        raise argparse.ArgumentTypeError(f"n_boot must be between 1 and {MAX_BOOTSTRAPS}")
    return parsed


def nw_auto_lags(n: int) -> int:
    """Newey-West (1994) automatic bandwidth: floor(4 (n/100)^(2/9))."""
    if n < 2:
        return 0
    return int(math.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))


def newey_west_se_mean(returns, lags: int | None = None) -> float:
    """Heteroskedasticity- and autocorrelation-consistent (Bartlett-kernel)
    standard error of the *sample mean* of a return series."""
    x = _clean(returns)
    n = len(x)
    if n < 2:
        return float("nan")
    if lags is None:
        lags = nw_auto_lags(n)
    if not isinstance(lags, int) or isinstance(lags, bool) or lags < 0:
        raise ValueError("lags must be a non-negative integer")
    e = x - x.mean()
    s = float(e @ e) / n  # gamma_0
    for l in range(1, min(lags, n - 1) + 1):
        w = 1.0 - l / (lags + 1.0)  # Bartlett weight
        s += 2.0 * w * (float(e[l:] @ e[:-l]) / n)
    s = max(s, 0.0)  # Bartlett kernel is PSD; guard floating-point only
    return math.sqrt(s / n)


def mean_tstat(returns, lags: int | None = None) -> float:
    """Newey-West t-statistic for H0: mean return = 0."""
    x = _clean(returns)
    se = newey_west_se_mean(x, lags)
    if not math.isfinite(se) or se == 0.0:
        return 0.0
    return float(x.mean() / se)


def normal_two_sided_p(t: float) -> float:
    """Two-sided p-value of a t-stat under the normal approximation."""
    if isinstance(t, bool):
        raise ValueError("t must be finite")
    try:
        normalized = float(t)
    except (TypeError, ValueError) as exc:
        raise ValueError("t must be finite") from exc
    if not math.isfinite(normalized):
        raise ValueError("t must be finite")
    return math.erfc(abs(normalized) / math.sqrt(2.0))


def annualised_sharpe(returns, periods_per_year: float) -> float:
    """Annualised Sharpe of a per-period return series (zero risk-free)."""
    if not math.isfinite(periods_per_year) or periods_per_year <= 0:
        raise ValueError("periods_per_year must be finite and positive")
    x = _clean(returns)
    if len(x) < 2:
        return 0.0
    sd = x.std(ddof=0)
    if sd == 0.0:
        return 0.0
    return float(x.mean() / sd * math.sqrt(periods_per_year))


def stationary_bootstrap_indices(n: int, avg_block: float, rng) -> np.ndarray:
    """Politis-Romano stationary-bootstrap resample indices for a length-n
    series. Geometric block lengths (mean `avg_block`) with wrap-around starts
    preserve serial dependence. Returns exactly n indices."""
    if not isinstance(n, int) or isinstance(n, bool) or n < 0:
        raise ValueError("n must be a non-negative integer")
    if not math.isfinite(avg_block) or avg_block <= 0:
        raise ValueError("avg_block must be finite and positive")
    if n == 0:
        return np.empty(0, dtype=int)
    p = 1.0 / max(avg_block, 1.0)
    blocks, total = [], 0
    while total < n:
        start = int(rng.integers(0, n))
        length = min(int(rng.geometric(p)) if p < 1.0 else 1, n - total)
        blocks.append((start + np.arange(length)) % n)
        total += length
    return np.concatenate(blocks)[:n]


def bootstrap_sharpe_ci(returns, periods_per_year: float, n_boot: int = 2000,
                        avg_block: float | None = None, alpha: float = 0.05,
                        seed: int = 0) -> dict:
    """Stationary-bootstrap CI for the annualised Sharpe and the bootstrap
    probability that the true Sharpe is <= 0."""
    if not math.isfinite(periods_per_year) or periods_per_year <= 0:
        raise ValueError("periods_per_year must be finite and positive")
    if not isinstance(n_boot, int) or isinstance(n_boot, bool) \
            or not 1 <= n_boot <= MAX_BOOTSTRAPS:
        raise ValueError(f"n_boot must be between 1 and {MAX_BOOTSTRAPS}")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    x = _clean(returns)
    n = len(x)
    if n < 3:
        return {"sharpe": annualised_sharpe(x, periods_per_year),
                "ci_low": float("nan"), "ci_high": float("nan"),
                "p_sharpe_le_0": float("nan"), "n_boot": 0, "avg_block": 0}
    if avg_block is None:
        avg_block = max(2.0, float(round(n ** (1.0 / 3.0))))  # ~ T^(1/3) rule
    if not math.isfinite(avg_block) or avg_block <= 0:
        raise ValueError("avg_block must be finite and positive")
    rng = np.random.default_rng(seed)
    sr = np.empty(n_boot)
    for b in range(n_boot):
        idx = stationary_bootstrap_indices(n, avg_block, rng)
        sr[b] = annualised_sharpe(x[idx], periods_per_year)
    lo, hi = np.quantile(sr, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {"sharpe": annualised_sharpe(x, periods_per_year),
            "ci_low": float(lo), "ci_high": float(hi),
            "p_sharpe_le_0": float((sr <= 0.0).mean()),
            "n_boot": n_boot, "avg_block": float(avg_block)}


def significance_report(returns, periods_per_year: float, label: str = "",
                        n_boot: int = 2000, seed: int = 0) -> dict:
    """One-shot return-level significance summary combining the HAC mean t-stat,
    the annualised Sharpe, and the stationary-bootstrap Sharpe CI."""
    x = _clean(returns)
    t = mean_tstat(x)
    boot = bootstrap_sharpe_ci(x, periods_per_year, n_boot=n_boot, seed=seed)
    n = len(x)
    years = n / periods_per_year if periods_per_year else float("nan")
    return {
        "label": label,
        "n_obs": n,
        "years": round(years, 2) if math.isfinite(years) else None,
        "mean_per_period": float(x.mean()) if n else 0.0,
        "sharpe_ann": round(boot["sharpe"], 3),
        "nw_lags": nw_auto_lags(n),
        "nw_t": round(t, 3),
        "nw_p": round(normal_two_sided_p(t), 4),
        "boot_ci_low": round(boot["ci_low"], 3),
        "boot_ci_high": round(boot["ci_high"], 3),
        "boot_p_sharpe_le_0": round(boot["p_sharpe_le_0"], 4),
        "significant_5pct": (normal_two_sided_p(t) < 0.05) and (boot["ci_low"] > 0),
    }


def newey_west_se_slope(x, y, lags: int | None = None) -> dict:
    """Newey-West (HAC) standard error and t-stat for the OLS slope of a single
    predictor in  y = a + b*x + e.

    This is the rigorous test for "does signal x predict outcome y" when both the
    regressor and the residuals can be serially correlated (overlapping windows,
    persistent signals). The HAC covariance is the Bartlett-kernel sandwich
    estimator with auto-bandwidth, matching the mean-test in this module.

    Returns {slope, t, se, p, n, lags, r2}. Pure numpy.
    """
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    m = np.isfinite(xa) & np.isfinite(ya)
    xa, ya = xa[m], ya[m]
    n = len(xa)
    if n < 5 or xa.std() == 0.0:
        return {"slope": 0.0, "t": 0.0, "se": float("nan"), "p": 1.0,
                "n": n, "lags": 0, "r2": 0.0}
    X = np.column_stack([np.ones(n), xa])          # [1, x]
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ (X.T @ ya)
    resid = ya - X @ beta
    if lags is None:
        lags = nw_auto_lags(n)
    if not isinstance(lags, int) or isinstance(lags, bool) or lags < 0:
        raise ValueError("lags must be a non-negative integer")
    # HAC meat: S = sum_l w_l * (G_l + G_l'),  G_l = sum_t u_t u_{t-l} x_t x_{t-l}'
    u = resid.reshape(-1, 1)
    Xu = X * u                                      # n x 2 score contributions
    S = (Xu.T @ Xu)                                 # gamma_0
    for l in range(1, min(lags, n - 1) + 1):
        w = 1.0 - l / (lags + 1.0)
        G = Xu[l:].T @ Xu[:-l]
        S += w * (G + G.T)
    cov = XtX_inv @ S @ XtX_inv                     # sandwich
    se_b = math.sqrt(max(cov[1, 1], 0.0))
    t = beta[1] / se_b if se_b > 0 else 0.0
    ss_res = float(resid @ resid)
    ss_tot = float(((ya - ya.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return {"slope": float(beta[1]), "t": float(t), "se": float(se_b),
            "p": float(normal_two_sided_p(t)), "n": n, "lags": lags, "r2": r2}


def format_report(rep: dict) -> str:
    sig = "SIGNIFICANT" if rep["significant_5pct"] else "not significant"
    return (
        f"{rep['label']:<22} n={rep['n_obs']:>5} ({rep['years']}y)  "
        f"Sharpe={rep['sharpe_ann']:+.2f}  "
        f"NW t={rep['nw_t']:+.2f} (p={rep['nw_p']:.3f}, {rep['nw_lags']} lags)  "
        f"boot 95% CI=[{rep['boot_ci_low']:+.2f},{rep['boot_ci_high']:+.2f}]  "
        f"P(SR<=0)={rep['boot_p_sharpe_le_0']:.3f}  -> {sig}"
    )
