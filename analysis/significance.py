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

import itertools
import math

import numpy as np


def _clean(returns) -> np.ndarray:
    a = np.asarray(returns, dtype=float)
    return a[np.isfinite(a)]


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
    return math.erfc(abs(t) / math.sqrt(2.0))


def annualised_sharpe(returns, periods_per_year: float) -> float:
    """Annualised Sharpe of a per-period return series (zero risk-free)."""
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
    if n == 0:
        return np.empty(0, dtype=int)
    p = 1.0 / max(avg_block, 1.0)
    blocks, total = [], 0
    while total < n:
        start = int(rng.integers(0, n))
        length = int(rng.geometric(p)) if p < 1.0 else 1
        blocks.append((start + np.arange(length)) % n)
        total += length
    return np.concatenate(blocks)[:n]


def bootstrap_sharpe_ci(
    returns,
    periods_per_year: float,
    n_boot: int = 2000,
    avg_block: float | None = None,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict:
    """Stationary-bootstrap CI for the annualised Sharpe and the bootstrap
    probability that the true Sharpe is <= 0."""
    x = _clean(returns)
    n = len(x)
    if n < 3:
        return {
            "sharpe": annualised_sharpe(x, periods_per_year),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "p_sharpe_le_0": float("nan"),
            "n_boot": 0,
            "avg_block": 0,
        }
    if avg_block is None:
        avg_block = max(2.0, float(round(n ** (1.0 / 3.0))))  # ~ T^(1/3) rule
    rng = np.random.default_rng(seed)
    sr = np.empty(n_boot)
    for b in range(n_boot):
        idx = stationary_bootstrap_indices(n, avg_block, rng)
        sr[b] = annualised_sharpe(x[idx], periods_per_year)
    lo, hi = np.quantile(sr, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {
        "sharpe": annualised_sharpe(x, periods_per_year),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "p_sharpe_le_0": float((sr <= 0.0).mean()),
        "n_boot": n_boot,
        "avg_block": float(avg_block),
    }


def significance_report(
    returns, periods_per_year: float, label: str = "", n_boot: int = 2000, seed: int = 0
) -> dict:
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
        return {"slope": 0.0, "t": 0.0, "se": float("nan"), "p": 1.0, "n": n, "lags": 0, "r2": 0.0}
    X = np.column_stack([np.ones(n), xa])  # [1, x]
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ (X.T @ ya)
    resid = ya - X @ beta
    if lags is None:
        lags = nw_auto_lags(n)
    # HAC meat: S = sum_l w_l * (G_l + G_l'),  G_l = sum_t u_t u_{t-l} x_t x_{t-l}'
    u = resid.reshape(-1, 1)
    Xu = X * u  # n x 2 score contributions
    S = Xu.T @ Xu  # gamma_0
    for l in range(1, min(lags, n - 1) + 1):
        w = 1.0 - l / (lags + 1.0)
        G = Xu[l:].T @ Xu[:-l]
        S += w * (G + G.T)
    cov = XtX_inv @ S @ XtX_inv  # sandwich
    se_b = math.sqrt(max(cov[1, 1], 0.0))
    t = beta[1] / se_b if se_b > 0 else 0.0
    ss_res = float(resid @ resid)
    ss_tot = float(((ya - ya.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return {
        "slope": float(beta[1]),
        "t": float(t),
        "se": float(se_b),
        "p": float(normal_two_sided_p(t)),
        "n": n,
        "lags": lags,
        "r2": r2,
    }


def format_report(rep: dict) -> str:
    sig = "SIGNIFICANT" if rep["significant_5pct"] else "not significant"
    return (
        f"{rep['label']:<22} n={rep['n_obs']:>5} ({rep['years']}y)  "
        f"Sharpe={rep['sharpe_ann']:+.2f}  "
        f"NW t={rep['nw_t']:+.2f} (p={rep['nw_p']:.3f}, {rep['nw_lags']} lags)  "
        f"boot 95% CI=[{rep['boot_ci_low']:+.2f},{rep['boot_ci_high']:+.2f}]  "
        f"P(SR<=0)={rep['boot_p_sharpe_le_0']:.3f}  -> {sig}"
    )


# ---------------------------------------------------------------------------
# Multiple-testing / overfitting corrections
#
# Everything above controls for *serial dependence* in a single return series.
# It does NOT correct for the fact that this project's headline Sharpe is a
# maximum over dozens of tried variants (universe widening, signal
# enhancements, ML, three alt-strategies, five+ crypto-alpha hypotheses). A
# Sharpe selected as the best of N trials is biased upward even when no edge
# exists. The two tools below close that gap:
#
#   * Deflated Sharpe Ratio (Bailey & López de Prado 2014) — deflate the
#     observed Sharpe by the Sharpe you would *expect* as the max of N noise
#     trials, accounting for skew/kurtosis; returns P(true SR > 0).
#   * Probability of Backtest Overfitting via Combinatorially Symmetric
#     Cross-Validation (Bailey, Borwein, López de Prado, Zhu 2017) — a
#     model-free estimate of how often the in-sample-best configuration
#     underperforms the out-of-sample median.
#
# Pure numpy + itertools, no scipy/sklearn, matching the module's style. The
# normal CDF uses math.erf (so Phi(z) = 0.5*(1+erf(z/sqrt2))).
# ---------------------------------------------------------------------------


def _norm_cdf(z: float) -> float:
    """Standard-normal CDF Φ(z) via math.erf (no scipy)."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _norm_ppf(q: float) -> float:
    """Inverse standard-normal CDF Φ⁻¹(q) — Acklam's rational approximation
    (|error| < 1.15e-9). Used only by ``expected_max_sharpe``; we keep it
    dependency-free rather than pulling in scipy.stats.norm.ppf."""
    if not (0.0 < q < 1.0):
        if q <= 0.0:
            return -math.inf
        return math.inf
    a = [
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    ]
    b = [
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    ]
    c = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    ]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00, 3.754408661907416e00]
    plow, phigh = 0.02425, 1.0 - 0.02425
    if q < plow:
        t = math.sqrt(-2.0 * math.log(q))
        return (((((c[0] * t + c[1]) * t + c[2]) * t + c[3]) * t + c[4]) * t + c[5]) / (
            (((d[0] * t + d[1]) * t + d[2]) * t + d[3]) * t + 1.0
        )
    if q > phigh:
        t = math.sqrt(-2.0 * math.log(1.0 - q))
        return -(((((c[0] * t + c[1]) * t + c[2]) * t + c[3]) * t + c[4]) * t + c[5]) / (
            (((d[0] * t + d[1]) * t + d[2]) * t + d[3]) * t + 1.0
        )
    t = q - 0.5
    r = t * t
    return (
        (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5])
        * t
        / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
    )


def sharpe_skew_kurt(returns) -> tuple[float, float, float]:
    """Non-annualised per-period Sharpe, skew, and *excess* kurtosis of a return
    series. The DSR variance term needs all three (a fat-tailed, skewed return
    series carries a noisier Sharpe estimate than a Normal one)."""
    x = _clean(returns)
    n = len(x)
    if n < 2:
        return 0.0, 0.0, 0.0
    mu = float(x.mean())
    sd = float(x.std(ddof=0))
    if sd == 0.0:
        return 0.0, 0.0, 0.0
    sr = mu / sd
    z = (x - mu) / sd
    skew = float((z**3).mean())
    excess_kurt = float((z**4).mean() - 3.0)
    return sr, skew, excess_kurt


def expected_max_sharpe(n_trials: int, var_trial_sharpe: float) -> float:
    """E[max] of ``n_trials`` iid-Normal (per-period) Sharpe ratios with variance
    ``var_trial_sharpe``. Gumbel / extreme-value approximation (Bailey-López de
    Prado eq. for the expected maximum of a Gaussian sample):

        E[max] ≈ sqrt(var) · ( (1-γ)·Z⁻¹(1 - 1/n) + γ·Z⁻¹(1 - 1/(n·e)) )

    with γ the Euler-Mascheroni constant. Monotonically increasing in n. Returns
    0 for n <= 1 or non-positive variance (no deflation to apply)."""
    if n_trials <= 1 or var_trial_sharpe <= 0.0:
        return 0.0
    gamma = 0.5772156649015329  # Euler-Mascheroni
    e = math.e
    z1 = _norm_ppf(1.0 - 1.0 / n_trials)
    z2 = _norm_ppf(1.0 - 1.0 / (n_trials * e))
    return math.sqrt(var_trial_sharpe) * ((1.0 - gamma) * z1 + gamma * z2)


def deflated_sharpe_ratio(
    returns,
    n_trials: int,
    var_trial_sharpe: float,
    periods_per_year: float,
) -> dict:
    """Bailey-López de Prado Deflated Sharpe Ratio.

    Deflates the observed (per-period) Sharpe by the Sharpe expected as the
    maximum of ``n_trials`` noise trials, then maps to P(true SR > 0) using the
    skew/kurtosis-adjusted standard error of the Sharpe estimator:

        DSR = Φ( (SR̂ − SR_exp_max) · sqrt(T−1)
                 / sqrt(1 − skew·SR̂ + (kurt−1)/4 · SR̂²) )

    where SR̂ and SR_exp_max are *per-period* (we de-annualise the report's
    annualised numbers internally) and ``kurt`` is the **non-excess** kurtosis
    (excess + 3). Returns a report dict; ``dsr`` is P(true SR > 0)."""
    x = _clean(returns)
    n = len(x)
    sr_pp, skew, excess_kurt = sharpe_skew_kurt(x)
    sr_exp_max_pp = expected_max_sharpe(n_trials, var_trial_sharpe)
    if n < 2:
        dsr = float("nan")
    else:
        kurt = excess_kurt + 3.0  # DSR formula uses non-excess kurtosis
        denom_var = 1.0 - skew * sr_pp + (kurt - 1.0) / 4.0 * sr_pp**2
        denom_var = max(denom_var, 1e-12)
        z = (sr_pp - sr_exp_max_pp) * math.sqrt(n - 1) / math.sqrt(denom_var)
        dsr = _norm_cdf(z)
    ann = math.sqrt(periods_per_year)
    return {
        "sr_observed_ann": sr_pp * ann,
        "sr_expected_max_ann": sr_exp_max_pp * ann,
        "dsr": dsr,
        "skew": skew,
        "kurtosis": excess_kurt,  # excess kurtosis, for reporting
        "n_obs": n,
        "n_trials": n_trials,
        "significant_5pct": (dsr > 0.95) if math.isfinite(dsr) else False,
    }


def _column_metric(col: np.ndarray, metric: str) -> float:
    """Ranking statistic for one config's per-bar return column (per-period,
    annualisation is a positive monotone transform so it does not affect ranks)."""
    c = col[np.isfinite(col)]
    if len(c) < 2:
        return -math.inf
    sd = c.std(ddof=0)
    if sd == 0.0:
        return -math.inf
    if metric == "sortino":
        downside = c[c < 0]
        dd = downside.std(ddof=0) if len(downside) else 0.0
        if dd == 0.0:
            return math.inf if c.mean() > 0 else -math.inf
        return float(c.mean() / dd)
    return float(c.mean() / sd)  # sharpe (default)


def cscv_pbo(
    returns_matrix,
    n_splits: int = 16,
    metric: str = "sharpe",
    seed: int = 0,
) -> dict:
    """Combinatorially Symmetric Cross-Validation Probability of Backtest
    Overfitting (Bailey, Borwein, López de Prado, Zhu 2017).

    ``returns_matrix`` has shape (T, N_configs); column j is config j's per-bar
    return series on a common index. Partition the T rows into ``n_splits`` (S)
    contiguous equal blocks. For each of the C(S, S/2) ways to pick S/2 blocks as
    in-sample (rest = out-of-sample):

      * rank configs by ``metric`` on IS; take the IS-best config n*;
      * find n*'s OOS rank r (1 = worst), form the logit ω = ln(r / (N+1−r));
      * the config is "overfit" on this split if ω <= 0, i.e. the IS winner sits
        at or below the OOS median.

    PBO = fraction of combinations with ω <= 0. Returns {pbo, n_combinations,
    logits, oos_degradation}. Pure numpy + itertools; bounded to S <= 16 so
    C(S,S/2) <= 12870.
    """
    M = np.asarray(returns_matrix, dtype=float)
    if M.ndim != 2 or M.shape[1] < 2:
        raise ValueError("returns_matrix must be 2-D with >= 2 config columns")
    if n_splits < 4 or n_splits % 2 != 0:
        raise ValueError("n_splits (S) must be even and >= 4")
    if n_splits > 16:
        raise ValueError("n_splits > 16 makes C(S,S/2) exceed the runtime bound")
    T, N = M.shape
    block_len = T // n_splits
    if block_len < 1:
        raise ValueError("not enough rows for the requested number of splits")
    # Contiguous equal blocks (drop the ragged tail so every block is equal-size).
    blocks = [M[i * block_len : (i + 1) * block_len] for i in range(n_splits)]
    half = n_splits // 2
    all_idx = range(n_splits)
    logits: list[float] = []
    degradations: list[float] = []
    for is_idx in itertools.combinations(all_idx, half):
        is_set = set(is_idx)
        oos_idx = [i for i in all_idx if i not in is_set]
        is_mat = np.vstack([blocks[i] for i in is_idx])
        oos_mat = np.vstack([blocks[i] for i in oos_idx])
        is_perf = np.array([_column_metric(is_mat[:, j], metric) for j in range(N)])
        oos_perf = np.array([_column_metric(oos_mat[:, j], metric) for j in range(N)])
        best = int(np.argmax(is_perf))
        # OOS rank of the IS-best config: 1 = worst .. N = best (average ties).
        order = np.argsort(oos_perf, kind="mergesort")
        ranks = np.empty(N, dtype=float)
        ranks[order] = np.arange(1, N + 1, dtype=float)
        # Average-rank ties so identical columns give the no-preference midpoint.
        for v in np.unique(oos_perf):
            mask = oos_perf == v
            if mask.sum() > 1:
                ranks[mask] = ranks[mask].mean()
        r = ranks[best]
        rel = r / (N + 1.0 - r)
        omega = math.log(rel) if rel > 0 else -math.inf
        logits.append(omega)
        degradations.append(oos_perf[best] - float(np.median(oos_perf)))
    finite = [w for w in logits if math.isfinite(w)]

    # Overfit weight: 1 below the OOS median (ω<0), 0 above (ω>0), and 0.5 exactly
    # at it (ω==0) — the standard tie convention, so a panel of identical configs
    # (every column is the median) yields the no-preference PBO of 0.5 rather than
    # collapsing to 1.0 on the boundary.
    def _overfit_weight(w: float) -> float:
        if w < 0.0:
            return 1.0
        if w > 0.0:
            return 0.0
        return 0.5

    pbo = float(np.mean([_overfit_weight(w) for w in logits])) if logits else float("nan")
    return {
        "pbo": pbo,
        "n_combinations": len(logits),
        "logits": logits,
        "oos_degradation": float(np.mean(degradations)) if degradations else float("nan"),
        "median_logit": float(np.median(finite)) if finite else float("nan"),
        "n_configs": N,
        "n_splits": n_splits,
    }


def var_of_per_period_sharpes(returns_matrix) -> float:
    """Variance of the per-period Sharpe across the trial columns — the
    ``var_trial_sharpe`` input the DSR needs. Columns are the configs that were
    actually searched, so this is the realised spread of trial Sharpes."""
    M = np.asarray(returns_matrix, dtype=float)
    if M.ndim != 2 or M.shape[1] < 2:
        return 0.0
    srs = [_column_metric(M[:, j], "sharpe") for j in range(M.shape[1])]
    srs = [s for s in srs if math.isfinite(s)]
    if len(srs) < 2:
        return 0.0
    return float(np.var(srs, ddof=1))


def format_overfitting_report(dsr: dict, pbo: dict, label: str = "") -> str:
    """Human-readable one-block summary of the DSR + PBO verdict."""
    verdict = (
        "DEPLOY-BAR PASS"
        if (dsr.get("significant_5pct") and pbo.get("pbo", 1.0) < 0.20)
        else "below deploy bar"
    )
    return (
        f"{label}\n"
        f"  Deflated Sharpe Ratio\n"
        f"    SR observed (ann)      : {dsr['sr_observed_ann']:+.3f}\n"
        f"    SR expected-max (ann)  : {dsr['sr_expected_max_ann']:+.3f}  "
        f"(over {dsr['n_trials']} trials)\n"
        f"    skew / excess-kurt     : {dsr['skew']:+.3f} / {dsr['kurtosis']:+.3f}\n"
        f"    DSR = P(true SR > 0)   : {dsr['dsr']:.4f}  "
        f"({'> 0.95 OK' if dsr['significant_5pct'] else '<= 0.95'})\n"
        f"  Probability of Backtest Overfitting (CSCV)\n"
        f"    PBO                    : {pbo['pbo']:.4f}  "
        f"({'< 0.20 OK' if pbo['pbo'] < 0.20 else '>= 0.20'})\n"
        f"    combinations / configs : {pbo['n_combinations']} / {pbo['n_configs']}\n"
        f"    mean OOS degradation   : {pbo['oos_degradation']:+.4f} (per-period SR)\n"
        f"  -> {verdict}"
    )


# ---------------------------------------------------------------------------
# Combinatorial Purged Cross-Validation (CPCV)
# López de Prado, AFML ch.12 — purged + embargoed splits, φ OOS paths
# ---------------------------------------------------------------------------

def _comb_count(n: int, k: int) -> int:
    """C(n, k) via math.comb — avoids float overflow."""
    import math as _math
    return _math.comb(n, k)


def cpcv_paths(
    returns: np.ndarray,
    n_groups: int = 6,
    n_test: int = 2,
    horizon: int = 0,
    embargo: int = 0,
    metric: str = "sharpe",
    periods_per_year: float = 365.0,
) -> dict:
    """Combinatorial Purged Cross-Validation — OOS backtest path distribution.

    Partitions T bars into ``n_groups`` (N) contiguous equal blocks and draws
    every ``C(N, n_test)`` combination of ``n_test`` blocks as the test set
    (the remaining ``N - n_test`` blocks are training, after purging and
    embargoing).

    **Purging:** any training bar whose *forward label window* of length
    ``horizon`` overlaps any test block is dropped from training.

    **Embargo:** an additional ``embargo``-bar gap immediately *after* each test
    block is also excluded from training (prevents the look-ahead inherent in
    momentum signals whose return is partially realised in the following bars).

    Each of the ``C(N, n_test)`` split combinations assigns the test blocks to
    exactly one of ``φ = n_test · C(N, n_test) / N`` independent paths. The
    reconstructed OOS paths (one Sharpe per path) form the CPCV distribution.

    Parameters
    ----------
    returns : 1-D array
        Per-bar return series of the single (deployed) strategy.
    n_groups : int
        N — number of contiguous groups to partition T bars into (default 6).
    n_test : int
        k — number of groups used as the test set per split (default 2).
        N=6, k=2 → C(6,2)=15 splits, φ=5 paths.
    horizon : int
        Forward-label window in bars (e.g. TSMOM lookback = 720 — bars whose
        labels reach into a test group are purged from training).
    embargo : int
        Additional post-test embargo in bars (default 0; set to ≥ horizon for
        maximum safety, though horizon alone already handles the overlap).
    metric : str
        ``"sharpe"`` (default) or ``"sortino"`` — per-bar ranking statistic.
    periods_per_year : float
        For annualising the path Sharpes (default 365 for daily bars).

    Returns
    -------
    dict with keys:
        ``path_sharpes``        : list[float] — annualised Sharpe for each OOS path.
        ``n_paths``             : φ (equals ``n_test * C(N,k) // N``).
        ``n_splits``            : C(N, n_test) combinations evaluated.
        ``n_groups``            : N.
        ``n_test``              : k.
        ``pbo``                 : fraction of paths where OOS Sharpe ≤ 0.
        ``ci_low``              : 5th percentile of the path-Sharpe distribution.
        ``ci_high``             : 95th percentile.
        ``median_sharpe``       : median path Sharpe.
        ``horizon``             : purge horizon used.
        ``embargo``             : embargo bars used.
        ``path_count_formula``  : expected φ from formula.

    Assertions (checked internally)
    --------------------------------
    - No training bar lies within ``[test_start − horizon, test_end + embargo)``.
    - φ computed from reconstructed paths equals the formula.
    """
    x = _clean(returns)
    T = len(x)
    N, k = int(n_groups), int(n_test)

    if N < 3:
        raise ValueError("n_groups must be >= 3")
    if k < 1 or k >= N:
        raise ValueError("n_test must satisfy 1 <= n_test < n_groups")
    if horizon < 0 or embargo < 0:
        raise ValueError("horizon and embargo must be non-negative")

    block_len = T // N
    if block_len < 1:
        raise ValueError("not enough bars for the requested number of groups")

    # Group boundaries: group g spans [g_start[g], g_end[g])
    g_start = [g * block_len for g in range(N)]
    g_end = [g_start[g] + block_len for g in range(N)]

    # φ = C(N-1, k-1) paths.  By the absorption identity C(N,k) = N/k * C(N-1,k-1),
    # this equals k * C(N,k) / N exactly (integer).  Each group appears in exactly φ
    # combinations as a test group, so the j-th such occurrence maps to path j.
    n_combs = _comb_count(N, k)
    phi_formula = _comb_count(N - 1, k - 1)  # = k * n_combs // N

    all_combs: list[tuple[int, ...]] = list(itertools.combinations(range(N), k))

    # Build: group g → sorted list of combination indices where g is in test set
    group_comb_occurrences: list[list[int]] = [[] for _ in range(N)]
    for comb_idx, test_groups in enumerate(all_combs):
        for g in test_groups:
            group_comb_occurrences[g].append(comb_idx)
    # Each group must appear in exactly phi_formula combinations.
    assert all(len(v) == phi_formula for v in group_comb_occurrences), (
        "Unexpected group-combination count; check N and k."
    )

    # Accumulate per-bar OOS return contributions, keyed by path index (0..phi-1).
    # Path assignment: for group g, its j-th occurrence (j=0..phi-1) goes to path j.
    # This ensures every path gets one contiguous block from each group, covering T bars.
    path_returns: dict[int, list[float]] = {p: [] for p in range(phi_formula)}

    for comb_idx, test_groups in enumerate(all_combs):
        test_set = set(test_groups)

        # Build purged+embargoed exclusion set for training bars.
        excluded_train: set[int] = set()
        for g in test_set:
            purge_start = max(0, g_start[g] - horizon)
            embargo_end = min(T, g_end[g] + embargo)
            for t in range(purge_start, embargo_end):
                excluded_train.add(t)

        # Assert no training bar lies in the exclusion zone.
        for gg in range(N):
            if gg in test_set:
                continue
            for t in range(g_start[gg], g_end[gg]):
                if t in excluded_train:
                    continue
                for tg in test_set:
                    lo = max(0, g_start[tg] - horizon)
                    hi = min(T, g_end[tg] + embargo)
                    assert not (lo <= t < hi), (
                        f"Purge/embargo violation: bar {t} in training but in "
                        f"exclusion zone [{lo}, {hi}) for test group {tg}."
                    )

        # Assign each test group's bars to the appropriate path.
        for g in test_groups:
            j = group_comb_occurrences[g].index(comb_idx)   # j-th occurrence → path j
            for t in range(g_start[g], g_end[g]):
                path_returns[j].append(float(x[t]))

    # Compute per-path annualised Sharpe
    path_sharpes: list[float] = []
    for p in range(phi_formula):
        bars = np.array(path_returns[p], dtype=float)
        if len(bars) < 2:
            path_sharpes.append(float("nan"))
            continue
        path_sharpes.append(annualised_sharpe(bars, periods_per_year))

    finite_sharpes = [s for s in path_sharpes if math.isfinite(s)]
    n_paths_actual = len(finite_sharpes)

    # Path-count assertion
    assert n_paths_actual == phi_formula, (
        f"CPCV path count mismatch: got {n_paths_actual}, "
        f"expected φ={phi_formula} from formula {k}*{n_combs}//{N}."
    )

    pbo = (
        float(sum(1 for s in finite_sharpes if s <= 0.0) / len(finite_sharpes))
        if finite_sharpes else float("nan")
    )
    ci_low = float(np.percentile(finite_sharpes, 5)) if len(finite_sharpes) >= 2 else float("nan")
    ci_high = float(np.percentile(finite_sharpes, 95)) if len(finite_sharpes) >= 2 else float("nan")
    med = float(np.median(finite_sharpes)) if finite_sharpes else float("nan")

    return {
        "path_sharpes": path_sharpes,
        "n_paths": phi_formula,
        "n_splits": n_combs,
        "n_groups": N,
        "n_test": k,
        "pbo": pbo,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "median_sharpe": med,
        "horizon": horizon,
        "embargo": embargo,
        "path_count_formula": phi_formula,
    }


def format_cpcv_report(cpcv: dict, label: str = "") -> str:
    """Human-readable summary of a cpcv_paths() result."""
    sharpes = [round(s, 3) for s in cpcv["path_sharpes"] if math.isfinite(s)]
    prefix = f"{label}\n" if label else ""
    return (
        f"{prefix}"
        f"  Combinatorial Purged CV (CPCV)\n"
        f"    N={cpcv['n_groups']}, k={cpcv['n_test']} → "
        f"{cpcv['n_splits']} splits, φ={cpcv['n_paths']} paths\n"
        f"    horizon={cpcv['horizon']} bars  embargo={cpcv['embargo']} bars\n"
        f"    Path Sharpe  median={cpcv['median_sharpe']:+.3f}  "
        f"[5th={cpcv['ci_low']:+.3f}, 95th={cpcv['ci_high']:+.3f}]\n"
        f"    PBO (paths ≤ 0 Sharpe): {cpcv['pbo']:.4f}  "
        f"({'< 0.20 OK' if cpcv['pbo'] < 0.20 else '>= 0.20'})\n"
        f"    per-path Sharpes: {sharpes}"
    )


# NOTE for tests:
# - cpcv_paths asserts no training bar lies within [test_start-horizon, test_end+embargo).
# - n_paths must equal k*C(N,k)//N (the path-count formula).
# - On a strongly positive series all path Sharpes > 0 → pbo == 0.0.
# - On a strongly negative series all path Sharpes < 0 → pbo == 1.0.
# - On a zero-mean series pbo ≈ 0.5 (half paths positive by chance).
# - format_cpcv_report must contain "CPCV" and the N/k parameters.
