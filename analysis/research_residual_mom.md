# R13: Market-Neutral Residual-Momentum Sleeve — REFUTED

**Question.** XSMOM (cross-sectional momentum) was refuted as "just market beta".
A distinct test: beta-neutralise each asset vs the equal-weight crypto market
(causal rolling beta), then apply time-series momentum to the *residual*
(idiosyncratic) return. Is there asset-specific trend left once the shared factor
is hedged out — a return stream that could diversify the beta-loaded TSMOM book?

**Method.** Causal 336h rolling beta on the equal-weight market; residual = r −
β·mkt. TSMOM (lb=720, vol-target, daily) on the residual. Standalone Sharpe,
correlation to TSMOM, combined-book Sharpe. Net 10.5bp, 6-mo OOS.

## Results

| | FULL | IS | OOS | mean bp | HAC t (p) |
|---|---|---|---|---|---|
| residual-momentum sleeve | +0.206 | +0.362 | −1.907 | +0.034 | +0.46 (0.64) |

corr(residual-mom, TSMOM) = **+0.072**.

| combined w | FULL | IS | OOS |
|---|---|---|---|
| 0.0 | 1.360 | 1.538 | −0.339 |
| 0.25 | 1.353 | 1.556 | −0.617 |
| 0.5 | 1.298 | 1.513 | −0.867 |
| 1.0 | 1.130 | 1.347 | −1.255 |

## Verdict: REFUTED

The beta-neutralisation *works* — correlation to the TSMOM book collapses to
+0.07, confirming the shared market factor is removed. But there is **no
idiosyncratic momentum to harvest**: the residual sleeve's standalone Sharpe is
0.21 (insignificant, p=0.64) and its OOS Sharpe is −1.91. Adding it to TSMOM only
injects noise and degrades OOS at every weight. Taken with the XSMOM refutation,
this pins down the conclusion: **the momentum edge in crypto majors *is* the
shared market factor that TSMOM already captures** — once beta is hedged out, the
asset-specific residual carries no tradable trend. No diversification benefit. No
integration.
