"""
Hierarchical Risk Parity (HRP) — López de Prado (2016), *Building Diversified
Portfolios that Outperform Out of Sample*, J. Portfolio Management.

Why HRP, on top of the schemes already in ``analysis/portfolio_opt.py``
(equal / inverse-vol / min-variance / Kelly / MVO+turnover):

  * **Min-variance (Markowitz) is unstable.** It needs to invert the covariance
    matrix; with correlated, noisily-estimated sleeves the inverse blows tiny
    estimation errors into huge, unstable, often-extreme weights. The project's
    own optimiser had to *cap* the simplex and add a turnover penalty to tame it.
  * **Inverse-vol (naive risk parity) ignores correlation entirely.** It treats
    BTC and ETH (ρ≈0.8) as if they were independent, so it over-allocates to a
    cluster of near-duplicates.

HRP threads between the two: it never inverts the covariance matrix (so it is
numerically robust, like inverse-vol) yet it *does* use the correlation
structure (like min-variance) — by clustering the assets into a tree and
splitting risk top-down through that tree. The result is the documented
out-of-sample robustness of the López de Prado paper: lower realised variance
than inverse-vol and far more stable weights than min-variance.

This matters more as the book widens. At today's N=3 (BTC/ETH/SOL) the gap to
equal-weight is small; HRP is infrastructure for the N=8–15 universe the project
keeps eyeing (universe-widening was refuted as a *signal* lever, not as a
*portfolio-construction* one — see memory ``tsmom_significance``).

Algorithm (three stages — see ``docs/design_hrp.md`` for the full spec):

  1. **Tree clustering.** Correlation → distance d_ij = sqrt(0.5·(1−ρ_ij)) →
     agglomerative hierarchical clustering (Lance-Williams) → a linkage tree.
  2. **Quasi-diagonalisation.** Reorder rows/cols of the covariance matrix by the
     tree's leaf order so correlated assets sit adjacent and the matrix is as
     block-diagonal as a permutation can make it.
  3. **Recursive bisection.** Walk the ordered list top-down; at each split give
     the two halves inverse-variance-proportional weight, multiplying down the
     tree. Equal *risk* contribution, never inverting the covariance.

Pure numpy / pandas. ``scipy.cluster.hierarchy`` would be the obvious tool but
``import scipy`` HANGS in this environment (see the note in
``analysis/portfolio_opt.py``), so the linkage is implemented from scratch. The
book is small (N≲20), so the O(N³) generic agglomeration is irrelevant to
runtime.

Leak-freeness is the *caller's* responsibility: ``hrp_weights`` is a pure
function of the covariance/correlation you hand it. ``hrp_estimator`` is the
drop-in adapter for ``analysis.portfolio_opt.build_weights``, which only ever
feeds it the strictly-prior rolling window ``rets.iloc[t-window:t]`` — so wired
through that machinery HRP inherits the same leak-free, rebalance-throttled,
forward-filled weight path as every other scheme.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = [
    "corr_dist",
    "linkage",
    "quasi_diag",
    "hrp_weights",
    "hrp_estimator",
]


# ── stage 1: distance + linkage ─────────────────────────────────────────────


def corr_dist(corr: np.ndarray) -> np.ndarray:
    """Correlation distance matrix d_ij = sqrt(0.5·(1−ρ_ij)).

    This is a proper metric on the unit sphere: ρ=+1 → d=0 (identical),
    ρ=0 → d=0.707, ρ=−1 → d=1 (most distant). A NaN correlation (a constant /
    zero-variance sleeve over the window) is treated as ρ=0 — neither attracted
    to nor repelled by anything — so a flat sleeve cannot poison the tree.
    """
    corr = np.asarray(corr, dtype=float).copy()
    corr = np.where(np.isfinite(corr), corr, 0.0)
    np.fill_diagonal(corr, 1.0)
    d = np.sqrt(np.clip(0.5 * (1.0 - corr), 0.0, 1.0))
    np.fill_diagonal(d, 0.0)
    return d


def linkage(dist: np.ndarray, method: str = "single") -> np.ndarray:
    """Agglomerative hierarchical clustering, returning a SciPy-format linkage Z.

    ``Z`` has one row per merge: ``[cluster_a, cluster_b, distance, n_members]``.
    The original ``n`` items are ids ``0..n-1``; each merge creates a new id
    ``n, n+1, …``. Cluster-to-cluster distances are updated by the
    Lance-Williams recurrence, so ``method`` selects the linkage:

      * ``single``   — d(u,k) = min(d(i,k), d(j,k))   (nearest point; HRP default)
      * ``complete`` — d(u,k) = max(d(i,k), d(j,k))   (farthest point)
      * ``average``  — d(u,k) = (n_i·d(i,k)+n_j·d(j,k))/(n_i+n_j)  (UPGMA)

    Generic O(N³) — fine for a book of a few dozen sleeves and avoids the SLINK
    bookkeeping. Deterministic: ties broken by the first ``argmin``.
    """
    updates = {
        "single": lambda dik, djk, ni, nj: min(dik, djk),
        "complete": lambda dik, djk, ni, nj: max(dik, djk),
        "average": lambda dik, djk, ni, nj: (ni * dik + nj * djk) / (ni + nj),
    }
    if method not in updates:
        raise ValueError(f"unknown linkage method {method!r}; choose {sorted(updates)}")
    lw = updates[method]

    n = dist.shape[0]
    if n < 2:
        return np.empty((0, 4))

    D = np.asarray(dist, dtype=float).copy()
    np.fill_diagonal(D, np.inf)
    ids = list(range(n))  # active cluster id at each row/col of D
    size = {i: 1 for i in range(n)}
    nxt = n
    Z: list[list[float]] = []

    while len(ids) > 1:
        m = len(ids)
        i, j = np.unravel_index(np.argmin(D), D.shape)
        i, j = int(i), int(j)
        if i > j:
            i, j = j, i
        d_ij = float(D[i, j])
        ci, cj = ids[i], ids[j]
        ni, nj = size[ci], size[cj]
        new_id = nxt
        nxt += 1
        size[new_id] = ni + nj
        Z.append([float(ci), float(cj), d_ij, float(ni + nj)])

        # distance from the merged cluster to every surviving cluster
        new_col = np.array([lw(D[i, k], D[j, k], ni, nj) for k in range(m)], dtype=float)
        keep = [k for k in range(m) if k != i and k != j]
        D2 = D[np.ix_(keep, keep)]
        nr = new_col[keep]
        s = len(keep)
        D3 = np.full((s + 1, s + 1), np.inf)
        if s:
            D3[:s, :s] = D2
            D3[:s, s] = nr
            D3[s, :s] = nr
        np.fill_diagonal(D3, np.inf)
        D = D3
        ids = [ids[k] for k in keep] + [new_id]

    return np.array(Z, dtype=float)


# ── stage 2: quasi-diagonalisation ──────────────────────────────────────────


def quasi_diag(link: np.ndarray) -> list[int]:
    """Leaf order of the linkage tree — the López de Prado ``getQuasiDiag``.

    Recursively replace each non-leaf cluster id (>= n) by its two children,
    preserving order, until only original items (< n) remain. Reordering the
    covariance matrix by this permutation places the most-correlated assets
    adjacent, making the matrix as close to block-diagonal as a relabelling can.
    """
    if link.size == 0:
        return [0]
    link = link.astype(int)
    n = link.shape[0] + 1  # number of original items
    sort_ix = pd.Series([link[-1, 0], link[-1, 1]])
    while sort_ix.max() >= n:
        sort_ix.index = range(0, sort_ix.shape[0] * 2, 2)  # make space
        df0 = sort_ix[sort_ix >= n]  # clusters still to expand
        i = df0.index
        j = df0.values - n
        sort_ix[i] = link[j, 0]  # left child takes the slot
        df1 = pd.Series(link[j, 1], index=i + 1)  # right child goes just after
        sort_ix = pd.concat([sort_ix, df1]).sort_index()
        sort_ix.index = range(sort_ix.shape[0])
    return sort_ix.astype(int).tolist()


# ── stage 3: recursive bisection ────────────────────────────────────────────


def _ivp(cov: np.ndarray) -> np.ndarray:
    """Inverse-variance portfolio weights for a covariance block."""
    var = np.diag(cov)
    with np.errstate(divide="ignore", invalid="ignore"):
        ivp = np.where(var > 0, 1.0 / var, 0.0)
    s = ivp.sum()
    if s <= 0:
        return np.full(len(ivp), 1.0 / len(ivp))
    return ivp / s


def _cluster_var(cov: np.ndarray, items: list[int]) -> float:
    """Variance of an inverse-variance-weighted sub-portfolio over ``items``."""
    sub = cov[np.ix_(items, items)]
    w = _ivp(sub).reshape(-1, 1)
    return float((w.T @ sub @ w)[0, 0])


def _recursive_bisection(cov: np.ndarray, sort_ix: list[int]) -> pd.Series:
    """Top-down inverse-variance split through the quasi-diagonal order.

    Start every asset at weight 1. Split the ordered list in half; the two
    halves get factors α and 1−α with α = 1 − V₀/(V₀+V₁) (the *lower-variance*
    half gets the *larger* factor), where Vₖ is the cluster variance of half k.
    Multiply each half's running weight by its factor and recurse. The product
    of factors down each leaf's path is its final weight; weights sum to 1.
    """
    w = pd.Series(1.0, index=sort_ix)
    clusters = [sort_ix]
    while clusters:
        nxt: list[list[int]] = []
        for c in clusters:
            if len(c) <= 1:
                continue
            half = len(c) // 2
            c0, c1 = c[:half], c[half:]
            v0 = _cluster_var(cov, c0)
            v1 = _cluster_var(cov, c1)
            denom = v0 + v1
            alpha = 1.0 - v0 / denom if denom > 0 else 0.5
            w[c0] *= alpha
            w[c1] *= 1.0 - alpha
            nxt.extend([c0, c1])
        clusters = nxt
    return w


# ── top-level API ───────────────────────────────────────────────────────────


def hrp_weights(
    returns: pd.DataFrame | None = None,
    *,
    cov: np.ndarray | None = None,
    corr: np.ndarray | None = None,
    method: str = "single",
) -> pd.Series:
    """Hierarchical Risk Parity weights — long-only, sum to 1.

    Pass either a ``returns`` frame (columns = assets) or pre-computed ``cov`` and
    ``corr`` matrices (in which case ``returns`` is only used for its column
    labels, if given). Supplying the matrices lets the caller reuse a single
    rolling-window estimate for several schemes without recomputing.

    Degenerate cases are handled: 0 assets → empty; 1 asset → weight 1; a
    zero-variance sleeve drops out of the inverse-variance split but keeps a tree
    position via the ρ=0 distance fallback in :func:`corr_dist`.
    """
    if cov is None or corr is None:
        if returns is None:
            raise ValueError("provide `returns`, or both `cov` and `corr`")
        cov = returns.cov().to_numpy()
        corr = returns.corr().to_numpy()
    cov = np.asarray(cov, dtype=float)
    corr = np.asarray(corr, dtype=float)

    n = cov.shape[0]
    labels = list(returns.columns) if returns is not None else list(range(n))
    if n == 0:
        return pd.Series(dtype=float)
    if n == 1:
        return pd.Series([1.0], index=labels)

    dist = corr_dist(corr)
    link = linkage(dist, method=method)
    order = quasi_diag(link)
    w = _recursive_bisection(cov, order).sort_index()
    return pd.Series(w.to_numpy(), index=labels)


def hrp_estimator(window: np.ndarray, last: np.ndarray, **_) -> np.ndarray:
    """Adapter matching ``analysis.portfolio_opt`` estimator signature.

    ``window`` is a (bars × assets) array of *strictly-prior* sleeve returns;
    ``last`` (previous weights) is unused — HRP is memoryless. Register this in
    ``build_weights``'s ``estimators`` dict under ``"hrp"`` to get a leak-free,
    rebalance-throttled HRP weight path identical in plumbing to the other
    schemes. Returns a weight vector summing to 1, aligned to the window columns.
    """
    k = window.shape[1]
    if k == 1:
        return np.array([1.0])
    cov = np.cov(window, rowvar=False)
    corr = np.corrcoef(window, rowvar=False)
    w = hrp_weights(cov=cov, corr=corr)
    return w.to_numpy()
