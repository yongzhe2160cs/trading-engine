"""
Optimal portfolio construction over the per-asset TSMOM sleeves.

The deployable strategy (see TSMOM_*_FINDINGS / memory) runs one vol-targeted
TSMOM book per asset and combines them EQUAL-CAPITAL — `backtest_tsmom_portfolio`
just averages the per-asset net-return streams. Equal weight is the honest
default, but it ignores three things a portfolio desk would not:

  1. how much *total* risk to take (Kelly), vs the fixed 20% vol target;
  2. that the legs have different vols and non-zero correlation, so equal
     CAPITAL is not equal RISK (risk parity) nor minimum variance (MVO);
  3. that re-weighting every rebalance costs money (turnover penalty).

This module builds each of those weighting schemes on top of the SAME sleeve
returns and backtests them head-to-head against the equal-weight baseline.

Leak-free by construction
--------------------------
A sleeve return ``r_i(t)`` from ``tsmom_net_returns`` is realised over t→t+1
(it uses ``close.shift(-1)``). So a weight applied at bar t may only depend on
sleeve returns through t-1. Every estimator here is fitted on the rolling window
``rets.iloc[t-window : t]`` — strictly the rows *before* t (iloc end is
exclusive) — and weights are recomputed only on rebalance bars and held
(forward-filled) in between, mirroring the daily-rebalance live loop. A property
test perturbs a *future* return and asserts past weights are unchanged.

Cost model (comparable to the equal-weight baseline)
----------------------------------------------------
Portfolio net return at t = Σ_i w_i(t)·r_i(t) − weight_turnover(t)·cost_rate,
where each r_i already includes its own within-sleeve trading + funding cost,
and weight_turnover = Σ_i |w_i(t) − w_i(t-1)| is the *extra* cost of moving
capital between sleeves. Equal weight has constant w → zero weight turnover →
it reproduces the existing `backtest_tsmom_portfolio` average exactly, so every
scheme is measured against the baseline on identical footing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from strategy.tsmom import TsmomParams, tsmom_net_returns, book_vol_scalar

# NOTE ON THE OPTIMISER — why pure numpy, not scipy.optimize.
# The min-variance / MVO weights are a tiny box-constrained QP. The natural tool
# is scipy.optimize.minimize(SLSQP), but `import scipy` HANGS indefinitely in
# this environment (Python 3.14.5 / numpy 2.4.6 / scipy 1.17.1) — a top-level
# scipy import would freeze this module, the test suite and app.py. So the QP is
# solved with a self-contained projected sub-gradient descent over the capped
# simplex (below). It's deterministic, leak-free, and validated against the
# closed-form unconstrained min-variance solution (w ∝ Σ⁻¹·1) in the tests.

BARS_PER_YEAR = 24 * 365


# ── sleeve returns ──────────────────────────────────────────────────────────


def sleeve_returns(
    data: dict,
    params: TsmomParams | None = None,
    fee_bps: float = 5.5,
    slippage_bps: float = 5.0,
    funding_bps: float = 0.0,
) -> pd.DataFrame:
    """Per-asset TSMOM net-return streams aligned on their common index.

    This is the exact building block the equal-weight portfolio averages; every
    weighting scheme in this module re-weights these columns. Bars where any leg
    is missing are dropped so the weighted sum always mixes the same asset set.
    """
    p = params or TsmomParams()
    rets = {
        sym: tsmom_net_returns(df, p, fee_bps, slippage_bps, funding_bps)
        for sym, df in data.items()
    }
    frame = pd.DataFrame(rets).dropna(how="any")
    return frame


# ── weighting-scheme estimators (window → weight vector) ────────────────────
# Each estimator maps a window of past sleeve returns (np.ndarray, rows=bars,
# cols=assets) and the previously-held weights to a new long-only weight vector
# that sums to 1.


def _equal(window: np.ndarray, last: np.ndarray, **_) -> np.ndarray:
    k = window.shape[1]
    return np.full(k, 1.0 / k)


def _inverse_vol(window: np.ndarray, last: np.ndarray, **_) -> np.ndarray:
    """Risk parity (naive): weight ∝ 1/σ_i so each leg contributes equal risk
    under the zero-correlation assumption. The canonical 'risk parity' of the
    brief — inverse realised vol, normalised to sum 1."""
    vol = window.std(axis=0, ddof=0)
    inv = np.where(vol > 0, 1.0 / vol, 0.0)
    s = inv.sum()
    if s <= 0:
        k = window.shape[1]
        return np.full(k, 1.0 / k)
    return inv / s


def _project_capped_simplex(v: np.ndarray, cap: float, total: float = 1.0) -> np.ndarray:
    """Exact Euclidean projection of ``v`` onto {w : Σw = total, 0 ≤ w_i ≤ cap}.

    w_i(θ) = clip(v_i − θ, 0, cap) has Σ w_i(θ) monotone-decreasing and piecewise
    linear in θ, with breakpoints at {v_i} (asset leaves the lower 0-clip) and
    {v_i − cap} (asset hits the upper cap). The exact θ* lies between two adjacent
    breakpoints where the sum equals ``total``; we find it by scanning the sorted
    breakpoints and solving the linear segment in closed form. O(k log k), no
    iteration — much faster than bisection inside the optimiser's inner loop.
    """
    k = len(v)
    cap = max(cap, total / k)  # else the box can't reach the sum
    bps = np.sort(np.concatenate([v, v - cap]))

    def ssum(theta):
        return float(np.clip(v - theta, 0.0, cap).sum())

    # Find the bracket [bps[i], bps[i+1]] where the sum crosses `total`
    # (sum is decreasing in θ). Default to the far-right segment.
    lo, hi = bps[0] - 1.0, bps[-1] + 1.0
    if ssum(lo) <= total:  # degenerate (shouldn't happen with cap fix)
        return np.clip(v - lo, 0.0, cap)
    for a, b in zip(bps[:-1], bps[1:]):
        if ssum(b) <= total <= ssum(a):
            lo, hi = a, b
            break
    else:
        lo, hi = bps[-1], hi
    # On [lo, hi] the active (unclipped) set is fixed → sum is linear in θ. Solve.
    sa, sb = ssum(lo), ssum(hi)
    if sa == sb:
        theta = lo
    else:
        theta = lo + (sa - total) * (hi - lo) / (sa - sb)
    return np.clip(v - theta, 0.0, cap)


def _min_variance(
    window: np.ndarray,
    last: np.ndarray,
    w_max: float = 0.6,
    turnover_lambda: float = 0.0,
    iters: int = 500,
    tol: float = 1e-10,
    **_,
) -> np.ndarray:
    """Minimum-variance weights: minimise wᵀΣw s.t. Σw=1, 0≤w_i≤w_max.

    Mean-variance optimisation in its estimate-robust form — we deliberately use
    *minimum variance* (no expected-return input) because sample mean returns are
    far too noisy at this horizon to trust (the whole project's standing finding).
    With ``turnover_lambda>0`` an L1 transaction-cost term λ‖w−w_prev‖₁ is added
    to the objective so the optimiser only re-trades when the variance gain beats
    the cost (its sub-gradient is 0 at w=w_prev → a no-trade band).

    Solved by projected sub-gradient descent: step against 2Σw (+ λ·sign(w−w_prev))
    then project back onto the capped simplex. The smooth part is a convex
    quadratic, so a step of 1/(2·λ_max(Σ)) converges geometrically; we early-stop
    once the iterate settles (‖Δw‖∞ < tol).
    """
    k = window.shape[1]
    cov = np.atleast_2d(np.cov(window, rowvar=False))
    if cov.shape != (k, k) or not np.all(np.isfinite(cov)):
        return np.full(k, 1.0 / k)
    w_max = max(w_max, 1.0 / k)  # feasibility: each asset ≥1/k at the corner
    prev = last if (last is not None and len(last) == k) else np.full(k, 1.0 / k)

    # Min-variance is scale-invariant in Σ (argmin wᵀΣw on the simplex is
    # unchanged by Σ→cΣ). Per-bar return variances are ~1e-4, so the raw variance
    # gradient is tiny and needs a huge step — which then blows up the O(λ)
    # turnover gradient. Normalising Σ to unit max-eigenvalue puts the variance
    # gradient at O(1), so a step of 1/2 converges AND makes λ directly
    # comparable to (normalised) variance — the only scale at which the turnover
    # trade-off is interpretable.
    eigmax = float(np.linalg.eigvalsh(cov).max())
    if eigmax > 0:
        cov = cov / eigmax
    # Huber-smoothed L1 turnover term: penalty = λ·Σ √(d²+ε²), d = w−prev. Its
    # gradient λ·d/√(d²+ε²) → λ·sign(d), giving a no-trade band of width ~ε
    # (≈2% weight) — below that the pull-to-prev is gentle, so weights settle
    # near prev instead of chattering, which is what actually cuts turnover.
    # Smoothing this way (not raw sign()) makes the descent CONVERGE.
    eps = 0.02
    # Step from the total Lipschitz constant: smooth part = 2 (Σ normalised to
    # eigmax 1), Huber part ≤ λ/ε. Keeps the iteration stable for ANY λ — a fixed
    # step would overshoot once λ/ε dwarfs the variance curvature.
    lipschitz = 2.0 + (turnover_lambda / eps if turnover_lambda > 0 else 0.0)
    step = 1.0 / lipschitz
    w = _project_capped_simplex(prev.copy(), w_max)
    for _ in range(iters):
        grad = 2.0 * cov @ w
        if turnover_lambda > 0:
            d = w - prev
            grad = grad + turnover_lambda * d / np.sqrt(d * d + eps * eps)
        w_new = _project_capped_simplex(w - step * grad, w_max)
        if np.max(np.abs(w_new - w)) < tol:
            w = w_new
            break
        w = w_new
    return w


# ── weight builder (rolling, rebalanced, causal) ────────────────────────────


def build_weights(
    rets: pd.DataFrame,
    scheme: str = "equal",
    window: int = 720,
    rebalance: int = 24,
    warmup: int | None = None,
    w_max: float = 0.6,
    turnover_lambda: float = 0.0,
) -> pd.DataFrame:
    """Rolling, leak-free weight matrix for a scheme.

    Weights are recomputed only on rebalance bars (t % rebalance == 0) from the
    strictly-prior window ``rets.iloc[t-window:t]`` and forward-filled in
    between. ``scheme`` ∈ {equal, inverse_vol (risk parity), min_variance}.
    """
    estimators = {
        "equal": _equal,
        "inverse_vol": _inverse_vol,
        "risk_parity": _inverse_vol,
        "min_variance": _min_variance,
        "mvo": _min_variance,
    }
    if scheme not in estimators:
        raise ValueError(f"unknown scheme {scheme!r}; choose {sorted(estimators)}")
    est = estimators[scheme]
    k = rets.shape[1]
    n = len(rets)
    warmup = warmup if warmup is not None else window

    rows: dict = {}
    last = np.full(k, 1.0 / k)
    for t in range(0, n, max(1, rebalance)):
        if t < warmup or t < k + 1:
            w = np.full(k, 1.0 / k)
        else:
            win = rets.iloc[max(0, t - window) : t].values
            w = est(win, last, w_max=w_max, turnover_lambda=turnover_lambda)
        last = w
        rows[rets.index[t]] = w

    W = pd.DataFrame.from_dict(rows, orient="index", columns=rets.columns)
    # t=0 is always a rebalance bar, so the first row is always populated → no
    # leading NaN; ffill carries each rebalance weight to the held bars.
    W = W.reindex(rets.index).ffill()
    return W


# ── Kelly sizing ────────────────────────────────────────────────────────────


def kelly_fraction(returns) -> dict:
    """Kelly sizing diagnostics for a per-bar return stream.

    Two complementary reads:
      * Bernoulli Kelly (the brief's "win rate & win/loss ratio" form):
            f* = W − (1−W)/R,   W = P(win),  R = avg_win / avg_loss
        the optimal fraction to bet on a binary payoff. Reported for intuition.
      * Continuous Kelly leverage for a return *series*:  L* = μ / σ²
        the growth-optimal leverage when the bet is a continuously-sized
        position (which a vol-targeted book is). This is what we actually apply.

    Both collapse to "bet more when edge/odds are better", and we apply HALF of
    the continuous figure (fractional Kelly) — full Kelly is famously too
    aggressive once μ, σ are estimated with error.
    """
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    if len(r) == 0:
        return {
            "win_rate": 0.0,
            "payoff_ratio": 0.0,
            "kelly_bernoulli": 0.0,
            "kelly_leverage": 0.0,
            "half_kelly_leverage": 0.0,
            "n": 0,
        }
    wins = r[r > 0]
    losses = r[r < 0]
    win_rate = len(wins) / len(r)
    avg_win = wins.mean() if len(wins) else 0.0
    avg_loss = -losses.mean() if len(losses) else 0.0  # positive magnitude
    payoff = avg_win / avg_loss if avg_loss > 0 else float("inf")
    if np.isfinite(payoff) and payoff > 0:
        f_bern = win_rate - (1.0 - win_rate) / payoff
    else:
        f_bern = win_rate  # no losing bars observed
    mu = r.mean()
    var = r.var(ddof=0)
    lev = mu / var if var > 0 else 0.0
    return {
        "win_rate": float(win_rate),
        "payoff_ratio": float(payoff),
        "kelly_bernoulli": float(f_bern),
        "kelly_leverage": float(lev),
        "half_kelly_leverage": float(0.5 * lev),
        "n": int(len(r)),
    }


def kelly_leverage_series(
    ret: pd.Series,
    window: int = 720,
    rebalance: int = 24,
    fraction: float = 0.5,
    cap: float = 3.0,
    min_obs: int = 168,
) -> pd.Series:
    """Causal rolling fractional-Kelly leverage L(t) for a return stream.

    L(t) = clip(fraction · μ/σ² , 0, cap) estimated on ``ret.iloc[t-window:t]``
    (strictly prior bars → leak-free), recomputed each rebalance bar and held in
    between. Multiply the stream by L to get the Kelly-sized book; L≡1 is the raw
    fixed-vol-target book. Negative raw edge → L=0 (sit out), never go short the
    whole book on a noisy mean estimate.
    """
    n = len(ret)
    rows: dict = {}
    for t in range(0, n, max(1, rebalance)):
        win = ret.iloc[max(0, t - window) : t]
        if len(win) < min_obs:
            lev = 1.0
        else:
            mu = float(win.mean())
            var = float(win.var(ddof=0))
            lev = fraction * mu / var if var > 0 else 0.0
            lev = float(np.clip(lev, 0.0, cap))
        rows[ret.index[t]] = lev
    L = pd.Series(rows).reindex(ret.index).ffill().fillna(1.0)
    L.name = "kelly_leverage"
    return L


# ── metrics + weighted backtest ─────────────────────────────────────────────


def book_metrics(net: pd.Series, bars_per_year: int = BARS_PER_YEAR) -> dict:
    """Sharpe / Sortino / maxDD / return for a per-bar net-return stream."""
    net = net.fillna(0.0)
    equity = (1.0 + net).cumprod()
    mean = net.mean()
    std = net.std(ddof=0)
    sharpe = float(mean / std * np.sqrt(bars_per_year)) if std > 0 else 0.0
    downside = net[net < 0].std(ddof=0)
    sortino = float(mean / downside * np.sqrt(bars_per_year)) if downside > 0 else 0.0
    roll_max = equity.cummax()
    max_dd = float(((equity - roll_max) / roll_max).min()) if len(equity) else 0.0
    total_return = float(equity.iloc[-1] - 1.0) if len(equity) else 0.0
    years = max(len(net) / bars_per_year, 1e-9)
    cagr = (1.0 + total_return) ** (1.0 / years) - 1.0 if total_return > -1 else -1.0
    return {
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": max_dd,
        "total_return": total_return,
        "cagr": float(cagr),
        "calmar": float(cagr / abs(max_dd)) if max_dd < 0 else 0.0,
        "final_equity": float(equity.iloc[-1]) if len(equity) else 1.0,
    }


def backtest_weighted(
    rets: pd.DataFrame,
    weights: pd.DataFrame,
    cost_bps: float = 10.5,
    bars_per_year: int = BARS_PER_YEAR,
    book_target_vol: float | None = None,
    book_vol_window: int = 168,
    book_lev_min: float = 0.0,
    book_lev_max: float = 2.0,
) -> dict:
    """Backtest a weighted combination of sleeve returns.

    ``cost_bps`` (fee+slippage) is charged on weight turnover = Σ|Δw_i|, the
    capital reshuffled between sleeves each bar — this is *on top of* the
    within-sleeve costs already inside ``rets``. Equal (constant) weights →
    zero weight turnover → reproduces the plain average baseline.

    ``book_target_vol`` (default ``None`` = off) optionally re-scales the
    aggregate net book to a constant ex-ante annualised vol, mirroring
    ``backtest_tsmom_portfolio`` so the two engines stay consistent. The scalar
    is applied lagged one bar (leak-free) and after the weight-turnover cost.
    """
    w = weights.reindex(rets.index).ffill().fillna(0.0)
    gross = (w * rets).sum(axis=1)
    weight_turnover = w.diff().abs().sum(axis=1).fillna(w.abs().sum(axis=1))
    cost = weight_turnover * cost_bps / 10_000.0
    net = (gross - cost).fillna(0.0)
    book_lev = pd.Series(1.0, index=net.index)
    if book_target_vol is not None:
        book_lev = book_vol_scalar(
            net, book_target_vol, book_vol_window, bars_per_year, book_lev_min, book_lev_max
        )
        net = (book_lev.shift(1).fillna(1.0) * net).fillna(0.0)
    m = book_metrics(net, bars_per_year)
    m["avg_weight_turnover"] = float(weight_turnover.mean())
    m["total_weight_cost"] = float(cost.sum())
    m["net_returns"] = net
    m["weights"] = w
    m["mean_book_leverage"] = (
        float(book_lev.shift(1).fillna(1.0).mean()) if book_target_vol is not None else 1.0
    )
    return m
