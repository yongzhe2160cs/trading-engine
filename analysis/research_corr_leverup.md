# R11: Correlation-Conditional Leverage-UP — REFUTED (settles R8)

**Question.** R8 showed TSMOM Sharpe is 2.74 in the lowest-correlation quartile
vs ~0.4 in the highest, but *de-grossing* high-corr bars didn't help (they're
still positive-mean — cutting forfeits EV). The textbook-correct way to monetise
a high-Sharpe regime is to allocate **more** risk budget to it. So: lever the
book UP (1.25–2.0×) when causal correlation is in its bottom quartile, 1.0×
elsewhere (multiplier on the daily grid). Does *adding* EV where the book is most
efficient beat baseline OOS?

## Results

| config | FULL | IS (Δt) | OOS (Δt, p) |
|---|---|---|---|
| baseline | 1.360 | 1.538 | −0.339 |
| boost 1.25× low-corr | 1.391 | 1.565 (+2.26) | −0.353 (−1.24, 0.21) |
| boost 1.5× low-corr | 1.408 | 1.575 (+2.25) | −0.367 (−1.24, 0.21) |
| boost 2.0× low-corr | 1.415 | 1.567 (+2.24) | −0.395 (−1.24, 0.21) |
| continuous tilt a=0.5 | — | 1.580 | −0.443 (−0.44, 0.66) |
| continuous tilt a=1.0 | — | 1.579 | −0.558 (−0.45, 0.65) |

## Verdict: REFUTED — and it settles R8

Levering up the low-correlation regime improves IS Sharpe **significantly**
(Δt +2.26) — so R8's pattern is genuinely present in-sample and this is the
*correct* (EV-adding, not EV-forfeiting) way to exploit it. But it delivers
**no OOS benefit**: every boost level and the continuous tilt leave OOS Sharpe
slightly *worse* and insignificant (Δt −1.24, p=0.21). The causal
expanding-rank correlation regime lags the true state, and the recent OOS window
did not reward the tilt. This is the cleanest possible demonstration that the
strong correlation-Sharpe relationship is **diagnostic, not forward-tradable** —
closing out the R8 thread. No integration.
