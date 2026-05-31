# R7: Momentum-Conviction Sizing — REFUTED

**Question.** Baseline TSMOM uses direction = sign(trailing return), a binary ±1
that discards trend *magnitude*. Does scaling the direction by conviction — a
saturating function of the causal trailing-return z-score (z = ret_lb / (bar_vol
·√lb)) — improve risk-adjusted return? Weak/ambiguous trends would get smaller
positions, strong trends full size. (Vol-target weight unchanged; only the
direction in [−1,1] is replaced. Leak-free: z uses only trailing data.)

**Method.** Replace sign(z) with tanh(z/k) for k∈{0.5,1,2} and clip(z,−1,1).
Balanced 3-asset panel, daily rebalance, net 10.5bp, 6-month OOS holdout. HAC
t-stat on the per-bar return *difference* vs baseline.

## Results

| variant | FULL Sh | IS Sh | OOS Sh | IS Δ t | OOS Δ t (p) |
|---|---|---|---|---|---|
| sign (baseline) | **1.360** | **1.538** | −0.339 | — | — |
| tanh(z/0.5) | 1.290 | 1.473 | −0.606 | −2.03 | −0.28 (0.78) |
| tanh(z/1) | 1.288 | 1.455 | −0.490 | −2.64 | +0.05 (0.96) |
| tanh(z/2) | 1.325 | 1.474 | −0.352 | −2.95 | +0.20 (0.84) |
| clip(z,−1,1) | 1.243 | 1.409 | −0.528 | −2.37 | −0.05 (0.96) |

## Verdict: REFUTED

Every conviction variant has **lower** FULL and IS Sharpe than the binary sign,
and the in-sample degradation is **statistically significant** (IS Δ t = −2.0 to
−2.95). OOS deltas are all insignificant — no compensating benefit. The
inverse-vol *weight* already performs position sizing; multiplying the direction
by a conviction score merely under-weights the many mildly-trending bars that
still earn, adding noise without improving timing. The robust binary sign wins —
consistent with the prior refutation of decay/skip/multiscale signal
enhancements. No integration.
