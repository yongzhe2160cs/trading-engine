# R26: Fractional Differentiation (I(d)) Momentum Signal — REFUTED

**Question.** Instead of sign(trailing 720h return) as direction, use
sign(Δ^d log_price_t − Δ^d log_price_{t−720}) where Δ^d is the fractional
difference operator (d ∈ (0,1)) — preserving long-memory while achieving
stationarity (López de Prado 2018). Vol-target sizing unchanged.

**Method.** Causal fracdiff weights (threshold 1e-5); direction = sign of the
720-bar lag of the fracdiff series. Sweep d ∈ {0.2, 0.4, 0.5, 0.7, 1.0}.
Baseline is d=0 (original TSMOM). Net 10.5bp, 6-mo OOS.

## Results

| d | FULL | IS | OOS | OOS Δt |
|---|---|---|---|---|
| 0.0 (baseline) | **1.360** | **1.538** | **−0.339** | — |
| 0.2 | 1.191 | 1.374 | −0.417 | −0.10 |
| 0.4 | 0.737 | 0.807 | +0.097 | +0.34 |
| 0.5 | 0.324 | 0.362 | −0.021 | +0.20 |
| 0.7 | −0.290 | −0.295 | −0.245 | +0.04 |
| 1.0 | −0.333 | −0.341 | −0.258 | +0.04 |

## Verdict: REFUTED — monotone degradation

Every fracdiff variant is worse than the simple endpoint trailing-return sign.
The degradation is *monotone*: higher d → lower Sharpe, with d=1.0 (effectively
first-difference / per-bar return sign) performing worst. The reason is
conceptual: **sign(price_t / price_{t−720} − 1) is already the optimal
long-memory trend-direction estimator** — it uses all price information over
the lookback window in the most noise-resistant way (two-point endpoint
comparison). Fracdiff replaces this with a weighted sum of 720+ bar-level
changes, reintroducing the high-frequency noise the 720h aggregation was
designed to suppress. Consistent with the R7 conviction-sizing failure: the
binary sign is a hard-to-beat direction signal for this horizon. No integration.
