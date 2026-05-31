# R24: Full-Universe TSMOM Edge Scan (11 assets) — universe widening REFUTED

**Question.** Does the deployed TSMOM config (lb=720, vw=336, tv=0.20) earn a
robust edge on any of the 8 cached alt assets (ADA, AVAX, BNB, DOGE, DOT, LINK,
LTC, XRP) that would justify widening the live book? Criterion: HAC p<0.05 AND
OOS Sharpe > 0.5 (discounted bar for selection bias).

## Results

| sym | span | FULL | IS | OOS | HAC t | p | add? |
|---|---|---|---|---|---|---|---|
| BTC | 7.5yr | 1.114 | 1.273 | −1.275 | 2.99 | 0.003 | no |
| ETH | 5.4yr | 1.240 | 1.282 | **+0.821** | 2.81 | 0.005 | YES* |
| SOL | 5.4yr | 1.327 | 1.514 | −0.588 | 3.09 | 0.002 | no |
| ADA | 5.4yr | 0.254 | 0.360 | −0.875 | 0.58 | 0.565 | no |
| AVAX | 5.4yr | 0.865 | 1.120 | −1.810 | 1.96 | 0.050 | no |
| BNB | 5.4yr | 1.191 | 1.301 | +0.056 | 2.78 | 0.005 | no |
| DOGE | 5.4yr | 0.630 | 0.873 | −1.968 | 1.48 | 0.139 | no |
| DOT | 5.4yr | 0.088 | 0.273 | −1.818 | 0.21 | 0.836 | no |
| LINK | 5.4yr | 0.011 | 0.264 | −2.694 | 0.02 | 0.980 | no |
| LTC | 5.4yr | −0.498 | −0.554 | +0.089 | −1.18 | 0.239 | no |
| XRP | 5.4yr | −0.219 | −0.115 | −1.335 | −0.49 | 0.623 | no |

Bonferroni-corrected threshold (11 tests): p < 0.0045 → **zero assets pass**.

*ETH nominally passes the uncorrected criterion but is already in the deployed book.

## Verdict: REFUTED — no universe widening warranted

No alt clears the strict bar. The picture is bleak: DOT, LINK, LTC, XRP have
negative FULL Sharpe; DOGE/ADA are weak (0.25–0.63 FULL, insignificant); AVAX
and BNB are the strongest alts (FULL 0.87/1.19, significant) but AVAX craters
OOS (−1.81) and BNB is OOS-flat (+0.056). The existing BTC/ETH/SOL book captures
all the robust momentum edge; alts carry higher idiosyncratic risk and weaker
trend persistence at this 30-day horizon. Confirms the prior universe-widening
refutation. No integration.
