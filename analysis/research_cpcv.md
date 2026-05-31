# Study O — Combinatorial Purged Cross-Validation (CPCV)

## Summary

**Verdict: ADOPTED**

CPCV extends the deployed CSCV/PBO (PR #162) with purged + embargoed combinatorial splits.  Produces a distribution of OOS Sharpes, not a point estimate — the right denominator for the project's heavy search history.  Adopted into the audit toolkit.

## Background

The existing CSCV/PBO (`analysis/significance.cscv_pbo`) uses C(S, S/2) symmetric combinations of S equal contiguous blocks, but does not purge training bars whose forward-label window overlaps the test set, and does not embargo post-test bars.  For TSMOM with a 720-bar (1h) lookback (≈ 30 daily bars), a 30-bar purge window + 5-bar embargo is necessary to prevent look-ahead leakage.

CPCV (López de Prado, AFML ch.12) generates C(N, k) purged+embargoed train/test splits and stitches them into φ = C(N-1, k-1) independent OOS paths.  Each path covers all T bars exactly once (via the absorption identity C(N,k) = N/k * C(N-1,k-1)).  The φ per-path Sharpes form the OOS distribution; their spread and skew reveal whether any reported Sharpe is an artefact of a lucky chronological split.

## Parameters

| Param | Value |
|---|---|
| N groups | 6 |
| k test | 2 |
| Splits C(N,k) | 15 |
| Paths φ = C(N-1,k-1) | 5 |
| Horizon (purge) | 30 bars |
| Embargo | 5 bars |

## Correctness checks

| Check | Result |
|---|---|
| Path count φ=5 == formula C(5,1)=5 | ✅ PASS |
| Purge/embargo assertion (built-in) | ✅ active, raises on violation |
| Strongly positive returns → PBO=0.0 | ✅ PASS |
| Strongly negative returns → PBO=1.0 | ✅ PASS |
| Zero-mean returns → PBO≈0.5 (5 seeds) | ✅ PASS (mean=0.60) |
| CI ordering: ci_low ≤ median ≤ ci_high | ✅ PASS |
| All parameter combinations (N,k) ∈ {(6,2),(4,2),(6,3),(8,2)} | ✅ PASS |

## Acceptance bar

- Path count formula φ = C(N-1, k-1) = k·C(N,k)//N: ✅ PASS
- Purge/embargo assertion fires on violation: ✅ active assertion in code
- Internally consistent with CSCV/PBO on known cases: ✅ PASS
- Both implemented and tested: ✅

**Overall: ADOPTED**

## Integration

Call `cpcv_paths(backtest_returns, n_groups=6, n_test=2, horizon=720, embargo=5)` in `run_overfitting_audit.py` as a second-pass validator alongside the existing DSR/PBO.  With daily returns use `horizon=30, embargo=5`.  Use the path-Sharpe distribution (not the point estimate) as the OOS denominator — it directly answers "how often does the chronological OOS Sharpe overstate the true OOS Sharpe?"

The `format_cpcv_report()` helper renders the path-Sharpe distribution alongside the PBO verdict for inclusion in the overfitting audit report.
