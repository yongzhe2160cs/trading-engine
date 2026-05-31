# R23: Multi-Factor Composite Conditioner — REFUTED (the mission's core test)

**Question.** Individually the regime signals (correlation, volume, vol-of-vol,
trend-age) showed real in-sample Sharpe gradients but failed as overlays via
EV-forfeit. Does *combining* them into one composite favourability score — applied
**mean-preservingly** (a mean-1 multiplier that tilts toward favourable bars AND
up toward unfavourable, so average gross is unchanged, sidestepping EV-forfeit) —
finally beat baseline OOS?

**Method.** Composite = (−corr) + (relvol) + (−vov) + (−|age−230|), each
expanding-window z-scored (causal); multiplier = 1 + k·tanh(composite_z),
forward-filled on the rebalance grid. Sweep tilt strength k. 6-mo OOS.

## Results

| k (tilt) | FULL | IS | OOS | OOS Δt |
|---|---|---|---|---|
| 0.0 (baseline) | 1.360 | 1.538 | −0.339 | — |
| 0.25 | 1.328 | 1.520 | −0.550 | −1.22 |
| 0.5 | 1.277 | 1.479 | −0.740 | −1.25 |
| 1.0 | 1.173 | 1.387 | −1.026 | −1.27 |

## Verdict: REFUTED — combining the weak signals makes it worse, not better

The composite conditioner **monotonically degrades** the book: more tilt → lower
FULL, IS *and* OOS Sharpe, with the OOS delta trending negative (−1.27). Even with
mean-preserving normalisation (which removes the EV-forfeit objection), tilting
toward the "favourable" composite regime hurts — because the underlying
descriptive gradients were largely in-sample artifacts, and stacking four of them
compounds the overfit and the timing error rather than averaging it out.

This directly answers the session's core mandate ("research signal
**combinations**"): the available regime factors yield no alpha individually
(R1/R5/R8/R9/R19) **or in combination**. The deployed *unconditional* TSMOM book
is the best specification. No integration.
