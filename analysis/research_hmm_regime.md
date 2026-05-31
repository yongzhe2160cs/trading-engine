# R3: HMM Trend/Mean-Revert Regime Gating — REFUTED

**Question.** Classify each bar trending vs mean-reverting with a 2-state HMM and
trade the validated TSMOM book only in the trending regime. Does gating add alpha?

**Method.** Pure-numpy 2-state Gaussian HMM (Baum-Welch) fit on Kaufman's
efficiency ratio (ER = |net move| / Σ|moves| over a trailing 48h window; high ER
= trending). **Fit on in-sample data only**; regime inference uses causal
*forward filtering* P(trend | obs₁..ₜ) — no smoothing look-ahead. Two overlays:
hard gate (flat unless P(trend) > 0.5) and soft scale (position × P(trend)).
6-month OOS holdout.

## Results

The HMM separates the regimes cleanly (trend-state ER mean ≈ 0.26 vs choppy ≈
0.07; ≈45% of bars labelled trending). But gating **hurts everywhere**:

| window | baseline | HMM hard-gate | HMM soft-scale |
|---|---|---|---|
| FULL | **+1.360** | +0.544 | +0.346 |
| IS | **+1.538** | +0.922 | +0.686 |
| OOS | −0.333 | **−3.084** | −2.833 |

OOS soft-overlay minus baseline: HAC t = −1.76, p = 0.078 (overlay is nearly
*significantly harmful*).

## Verdict: REFUTED

Gating by short-horizon trendiness cuts Sharpe roughly in half in-sample and
makes the OOS much worse. The reason is structural: the validated TSMOM uses a
**720h (30-day) lookback** — the trend it rides plays out over weeks, but a 48h
efficiency-ratio filter flattens the book during the short-term chop that occurs
*within* an intact long trend, discarding exactly the exposure that earns. The
long lookback already encodes regime persistence; a faster regime classifier
only adds noise and timing error. No integration. (Tried ER window=48; the
mechanism — horizon mismatch between a fast regime filter and a slow momentum
signal — is general and not a tuning artifact.)
