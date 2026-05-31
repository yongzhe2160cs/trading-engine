# R8: Correlation-Regime Gross Scaling — overlay REFUTED (but strong structural insight)

**Question.** The equal-weight BTC/ETH/SOL book relies on cross-asset
diversification. When the three become highly correlated (effective N→1), does
the edge weaken — and does de-grossing in high-correlation regimes improve
risk-adjusted return?

**Method.** Causal mean pairwise correlation over a trailing 168h window. Split
pooled net returns by correlation quartile; test a de-gross overlay (0.5× gross
in the top causal expanding-rank correlation quartile). Net 10.5bp, 6-month OOS.

## Results — the descriptive pattern is the strongest found this session

| corr quartile | n | mean bp | Sharpe | HAC t |
|---|---|---|---|---|
| Q0 (0.30–0.73) | 11665 | 0.57 | **2.737** | 3.18 |
| Q1 (0.73–0.80) | 11665 | 0.31 | 1.702 | 1.92 |
| Q2 (0.80–0.85) | 11664 | 0.06 | 0.353 | 0.41 |
| Q3 (0.85–0.93) | 11665 | 0.11 | 0.546 | 0.64 |

TSMOM Sharpe falls **monotonically** from 2.74 (low correlation) to ~0.4–0.5
(high correlation, insignificant). The book earns almost entirely when the three
assets are *decorrelated* — diversification is real and trends are more
idiosyncratically tradable.

But the de-gross overlay does **not** exploit it:

| window | baseline | corr-degross | Δ |
|---|---|---|---|
| FULL | 1.360 | 1.363 | +0.003 |
| IS | 1.538 | 1.529 | −0.009 |
| OOS | −0.339 | −0.750 | −0.411 |

OOS overlay-minus-baseline: HAC t = −0.21, p = 0.83.

## Verdict: REFUTED as overlay (keep the insight)

The high-correlation bars have *low Sharpe but still positive mean* (0.06–0.11
bp). De-grossing them forfeits positive EV while barely changing aggregate
risk-adjusted return (Sharpe is scale-invariant; cutting a low-Sharpe-but-
positive slice 50% is ≈neutral). There is no negative-mean regime to avoid and
no short to take, so correlation cannot be turned into a tradable gross-scaling
rule — confirmed by the OOS-neutral-to-negative overlay. **Structural takeaway:**
TSMOM's alpha is concentrated in low-correlation regimes; this is diagnostic
(and consistent with the existing off-by-default correlation overlay being
unhelpful) rather than an actionable signal. No integration.
