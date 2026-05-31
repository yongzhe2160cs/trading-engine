# R10: Downside-Vol (Semivariance) Targeting — REFUTED (backwards)

**Question.** Baseline TSMOM sizes by *total* realised vol, treating a
crash-prone asset and a steady riser with equal total vol identically. Does
sizing by *downside* semi-deviation (only negative bar returns) shrink exposure
ahead of crash regimes and improve Sortino / max-drawdown?

**Method.** Replace the vol estimator in weight = target_vol/vol with annualised
downside semi-vol; same sign/rebalance/cost/cap. Compare Sharpe, Sortino,
MaxDD IS vs OOS, plus HAC t on the per-bar return difference.

## Results

| book | window | Sharpe | Sortino | MaxDD |
|---|---|---|---|---|
| total-vol | FULL | 1.360 | 1.795 | −18.2% |
| total-vol | IS | 1.538 | 2.033 | −18.2% |
| total-vol | OOS | −0.339 | −0.444 | −11.6% |
| semi-vol | FULL | 1.436 | 1.894 | **−25.0%** |
| semi-vol | IS | 1.634 | 2.158 | **−25.0%** |
| semi-vol | OOS | −0.492 | −0.641 | −16.8% |

IS semi−total: HAC t = +3.98 (significant). OOS semi−total: t = −0.59, p = 0.55.

## Verdict: REFUTED — and the effect runs *opposite* to the thesis

Semi-vol lifts IS Sharpe significantly (+0.10), but for the wrong reason:
downside semi-vol is structurally **smaller** than total vol (it averages only
the negative half), so target_vol/semi_vol produces **larger** positions that hit
the max_leverage cap more often. This is a **disguised leverage increase**, not a
smarter risk allocation — and it shows: max drawdown *worsens* to −25.0% (vs
−18.2%), the exact opposite of the tail-risk-reduction hypothesis, and OOS Sharpe
is *worse* (−0.49 vs −0.34, insignificant). A genuine risk improvement would
deepen neither drawdowns nor OOS. The total-vol estimator is the correct sizing
basis. No integration.
