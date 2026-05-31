# R5: Vol-of-Vol (VoV) Signal — REFUTED

**Question.** Vol-targeting normalises the *level* of volatility but not its
*stability*. Does a high vol-of-vol (rolling std of realised vol = unstable
regime) predict weaker TSMOM returns, so that de-risking on high VoV adds alpha?

**Method.** Relative VoV = std(realised vol, 168h) / vol, computed causally from
the same realised-vol series TSMOM uses for sizing. (1) Pooled net-return Sharpe
by VoV quartile, (2) HAC regression of fwd net return on causal VoV, (3) a
de-risk overlay (0.5× in the top causal expanding-rank VoV quartile, no
look-ahead) compared IS vs OOS (6-month holdout).

## Results

| VoV quartile | n | mean bp | Sharpe | HAC t | p |
|---|---|---|---|---|---|
| Q0 | 34997 | 0.27 | 1.197 | 2.36 | 0.018 |
| Q1 | 34996 | 0.33 | 1.373 | 2.71 | 0.007 |
| Q2 | 34996 | 0.25 | 0.973 | 1.98 | 0.048 |
| Q3 (highest VoV) | 34996 | 0.21 | 0.848 | 1.68 | 0.092 |

HAC slope of net return on VoV: β = −0.00019, t = −1.67, **p = 0.094** (not
significant).

De-risk overlay:

| window | baseline | VoV-derisk | Δ |
|---|---|---|---|
| FULL | 1.360 | 1.387 | +0.027 |
| IS | 1.538 | 1.587 | +0.049 |
| **OOS** | **−0.333** | **−0.520** | **−0.187** |

OOS overlay-minus-baseline: HAC t = −0.41, p = 0.68.

## Verdict: REFUTED

Same pattern as R1 (vol level): the top VoV quartile shows a mild Sharpe decline
(0.85 vs ~1.2–1.4), in the predicted direction, but the regression is **not
significant** (p=0.094) and the de-risk overlay is a textbook in-sample overfit
— it improves IS Sharpe (+0.049) while *degrading* OOS (−0.187, insignificant).
Inverse-vol sizing already absorbs most regime-instability effects; the residual
VoV signal is too weak and not OOS-robust. No integration.
