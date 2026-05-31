# Design — Hierarchical Risk Parity (HRP)

> Status: **implemented** (`strategy/hrp.py`, `tests/test_hrp.py`).
> Author: Strategy Architect (Session 13). Companion to `ARCHITECTURE.md` §portfolio
> and `analysis/portfolio_opt.py`.

## 1. Problem

The deployable book runs one vol-targeted TSMOM sleeve per asset and combines
them. `analysis/portfolio_opt.py` already offers five combination schemes:
equal, inverse-vol (naive risk parity), min-variance, Kelly, and MVO+turnover.
Two structural weaknesses remain, and they get worse as the universe widens:

1. **Min-variance is estimation-error-maximising.** It inverts the covariance
   matrix; for correlated, noisily-estimated sleeves the inverse amplifies tiny
   estimation errors into extreme, unstable weights. The project's own optimiser
   had to *cap the simplex* and *add a turnover penalty* to keep it sane — both
   are symptomatic patches for the underlying instability.
2. **Inverse-vol ignores correlation.** It sizes each sleeve by `1/σ` as if all
   sleeves were independent. BTC and ETH (ρ≈0.8) are treated as two independent
   bets, so a cluster of near-duplicates is collectively over-weighted.

At N=3 the cost of these weaknesses is small (equal-weight is famously hard to
beat at low N). They become first-order as the book moves toward the N=8–15
universe the project keeps revisiting. HRP is the portfolio-construction
infrastructure for that widening — note universe-widening was refuted as a
*signal* lever (memory `tsmom_significance`), which says nothing about its value
once you have a robust *allocator*.

## 2. Why HRP

HRP (López de Prado, 2016) occupies the middle ground:

| Property | Inverse-vol | Min-variance | **HRP** |
|---|---|---|---|
| Uses correlation structure | ✗ | ✓ | ✓ |
| Inverts covariance matrix | ✗ | ✓ (unstable) | ✗ |
| Out-of-sample weight stability | high | low | high |
| Over-weights duplicate clusters | yes | no | no |

It achieves min-variance-like awareness of correlation **without ever inverting
the covariance matrix**, by replacing the global quadratic optimisation with a
*hierarchy*: cluster the assets into a tree, then allocate risk top-down through
that tree. López de Prado's simulations show lower realised out-of-sample
variance than inverse-vol and dramatically more stable weights than
min-variance.

## 3. Algorithm

Three stages. Let `C` be the sleeve correlation matrix and `Σ` the covariance
matrix, both estimated on the strictly-prior rolling window.

### Stage 1 — Tree clustering
```
d_ij      = sqrt( 0.5 · (1 − C_ij) )          # correlation distance, a true metric
linkage Z = agglomerate(d, method="single")   # Lance-Williams, SciPy-format Z
```
`d_ij ∈ [0,1]`: ρ=+1 → 0 (identical), ρ=0 → 0.707, ρ=−1 → 1. A NaN correlation
(a flat/zero-variance sleeve over the window) is mapped to ρ=0 so it cannot
poison the tree. Agglomeration merges the two nearest clusters repeatedly,
updating cluster-to-cluster distance by Lance-Williams:

```
single:   d(u,k) = min(d(i,k), d(j,k))
complete: d(u,k) = max(d(i,k), d(j,k))
average:  d(u,k) = (n_i·d(i,k) + n_j·d(j,k)) / (n_i + n_j)
```

### Stage 2 — Quasi-diagonalisation
```
order = quasi_diag(Z)         # recursively expand each cluster id to its leaves
```
Reordering rows/cols of `Σ` by `order` places the most-correlated assets
adjacent, so the matrix is as block-diagonal as a permutation can make it. This
is what lets the next stage treat contiguous slices as coherent risk clusters.

### Stage 3 — Recursive bisection
```
w = Series(1.0, index=order)
clusters = [order]
while clusters:
    next = []
    for c in clusters:
        if len(c) <= 1: continue
        c0, c1 = c[:len//2], c[len//2:]
        V0, V1 = cluster_var(Σ, c0), cluster_var(Σ, c1)   # IVP-weighted variance
        α = 1 − V0 / (V0 + V1)                              # lower-var half gets more
        w[c0] *= α ;  w[c1] *= (1 − α)
        next += [c0, c1]
    clusters = next
```
`cluster_var(Σ, items)` is the variance of the inverse-variance-weighted
sub-portfolio over `items` — `wᵀΣw` with `w ∝ 1/diag(Σ)`. The product of split
factors down each leaf's path is its final weight; weights are long-only and sum
to 1 by construction.

## 4. Implementation notes

- **Pure numpy/pandas.** `scipy.cluster.hierarchy` is the obvious tool, but
  `import scipy` *hangs* in this environment (documented in
  `analysis/portfolio_opt.py`). The linkage is therefore hand-rolled; generic
  O(N³) agglomeration is irrelevant at N≲20.
- **Leak-freeness is the caller's job.** `hrp_weights(returns=…)` /
  `hrp_weights(cov=…, corr=…)` is a *pure function* of the statistics handed in.
  The `hrp_estimator(window, last)` adapter matches the
  `analysis.portfolio_opt.build_weights` estimator signature, which only ever
  feeds the strictly-prior window `rets.iloc[t-window:t]`. Wired through that
  machinery (add `"hrp": hrp_estimator` to its `estimators` dict), HRP inherits
  the identical leak-free, rebalance-throttled, forward-filled weight path as the
  other schemes — and the existing property test (perturb a future return, assert
  past weights unchanged) covers it for free.

## 5. Wiring it in (one-line change, deferred to keep this PR additive)

```python
# analysis/portfolio_opt.py — build_weights.estimators
from strategy.hrp import hrp_estimator
estimators = { …, "hrp": hrp_estimator }
```
Then `build_weights(rets, scheme="hrp", window=720, rebalance=24)` and the
existing `backtest_weighted` A/B harness compares HRP head-to-head with
equal-weight on identical footing. This module ships the allocator; the wiring +
A/B is a follow-up so this PR stays purely additive (no behaviour change to the
shipped equal-weight default).

## 6. Acceptance / invariants (encoded in `tests/test_hrp.py`)

- weights long-only and sum to 1, for every linkage method;
- a cluster of correlated near-duplicates is **not** over-weighted the way
  inverse-vol would over-weight it (lone independent asset keeps > 1/N);
- lower-variance asset gets more weight, all else equal;
- linkage member-counts are consistent and `quasi_diag` is a permutation;
- degenerate shapes (N=1, empty, a zero-variance sleeve) don't crash;
- `hrp_estimator` honours the `(bars×assets) → weight vector summing to 1`
  contract and composes with the `build_weights` rolling loop.

## 7. Expected impact

Robustness, not headline Sharpe. At N=3 expect HRP ≈ equal-weight (small book,
little to cluster). The win is (a) a *stable* allocator that does not need
simplex caps or turnover penalties to behave, and (b) a construction that
degrades gracefully as N grows and correlation clusters appear — exactly where
equal-weight starts leaving risk-adjusted return on the table. Validate with the
existing `backtest_weighted` harness before any change to the shipped default;
treat a Calmar improvement at matched gross exposure as the bar, consistent with
how `portfolio_construction` memory framed the MVO+turnover win.
```
