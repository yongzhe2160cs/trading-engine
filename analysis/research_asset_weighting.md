# R20: Asset-Weighting Scheme (equal vs inverse-vol) — REFUTED

**Question.** The book equal-weights the per-asset TSMOM sleeves. Each sleeve
already vol-targets (20%), so equal-weight is ≈risk-parity by construction. Does
explicit causal inverse-vol (or inverse-sleeve-return-vol) weighting beat it?

**Method.** Equal vs inverse-price-vol (336h) vs inverse-sleeve-vol (720h),
causal, normalised to sum 1. FULL/IS/OOS Sharpe.

## Results

| scheme | FULL | IS | OOS |
|---|---|---|---|
| **equal-weight** | **1.360** | **1.538** | −0.339 |
| inverse price-vol | 1.253 | 1.423 | −0.385 |
| inverse sleeve-vol | 1.339 | 1.515 | −0.335 |

inverse-vol minus equal (OOS): HAC t = −0.60, p = 0.55.

## Verdict: REFUTED

Equal-weight is best (or tied) everywhere. Inverse-vol asset weighting is
**redundant double-counting** — the per-asset sleeves are already vol-targeted to
20%, so they carry roughly equal risk; re-weighting by inverse-vol over-corrects
and marginally hurts, with an insignificant OOS delta (p=0.55). Confirms the prior
portfolio-construction finding that equal-weight is hard to beat. The equal-weight
book is correctly specified. No integration.
