# R19: Trend-Age / Momentum-Decay Conditioning — REFUTED

**Question.** Does time since the current trend began predict TSMOM returns?
Young trends may whipsaw; old trends may be overextended (momentum-crash prone).
Can trading only mid-age trends add OOS value?

**Method.** Trend-age = bars since the last sign-flip of the 720h momentum
direction (causal). Split net returns by age quartile; test skip-young and
skip-old filters. Net of cost, 6-mo OOS.

## Results

| age quartile | n | mean bp | Sharpe | HAC t |
|---|---|---|---|---|
| Q0 [0–116h] | 35088 | 0.31 | 1.223 | 2.40 |
| Q1 [117–349h] | 34998 | 0.34 | **1.448** | 2.85 |
| Q2 [350–740h] | 34947 | 0.27 | 1.093 | 2.20 |
| Q3 [741–2711h] | 34953 | 0.14 | **0.592** | 1.19 |

Real decay pattern: mid-young trends earn best; very old trends (>740h) weakest.

| filter | IS | OOS | OOS Δt (p) |
|---|---|---|---|
| skip-young (age>116h) | 1.538→1.268 | −0.339→−1.173 | −0.65 (0.52) |
| skip-old (age<740h) | 1.538→**1.644** | −0.339→−0.348 | +0.08 (0.94) |

## Verdict: REFUTED

The momentum-decay gradient is genuine (old trends earn ~⅓ less), and skipping
old trends nudges IS Sharpe up (1.64). But OOS is **unchanged** (−0.339→−0.348,
p=0.94) — the old-trend bars are still **positive-mean** (0.14 bp), so cutting
them forfeits EV exactly as in R1/R5/R8/R9/R19's siblings. Skipping young trends
actively hurts (they're strong). No tradable trend-age edge; the deployed book
correctly holds trends regardless of age. No integration.
