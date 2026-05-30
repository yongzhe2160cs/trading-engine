# Cross-Sectional Momentum (XSMOM) — REFUTED on crypto

XSMOM (`strategy/xsmom.py`, Jegadeesh-Titman 1993) is the dollar-neutral
complement to the TSMOM survivor: rank the universe each day, **long the top-N
momentum names, short the bottom-N**. It was screened on the same 11-asset crypto
universe and the same significance machinery as TSMOM (daily rebalance,
conservative 1 bp/8h funding, Newey-West HAC t-stat + stationary-bootstrap Sharpe
CI). **It does not clear the bar in any form, and the long-only variant is just
long-crypto beta — not a selection edge.**

Reproduce: `python3 run_xsmom_compare.py --dir data/cache`
(11 assets, 1h, 2021-01-01 → 2026-05-30; PASS = HAC p<0.05 **and** bootstrap 95%
Sharpe CI excludes 0).

## Results (daily rebalance, funding 1 bp/8h, net of costs)

### Dollar-neutral (long top-N / short bottom-N)

| config | Sharpe | HAC p | boot CI | max DD | verdict |
|--------|-------:|------:|:-------:|-------:|:-------:|
| lb=720 2L/2S | +0.64 | 0.172 | [-0.34,+1.53] | **-83%** | not sig |
| lb=720 3L/3S | +0.49 | 0.306 | [-0.52,+1.40] | -73% | not sig |
| lb=336 2L/2S | +0.23 | 0.602 | [-0.74,+1.13] | -84% | not sig |
| lb=1440 2L/2S | +0.41 | 0.324 | [-0.48,+1.24] | -85% | not sig |

The best dollar-neutral config is far from significant (p=0.17) and every config
suffers a **73–85% drawdown**. The short leg is toxic in crypto: shorting the
weakest-momentum names means shorting assets prone to violent short squeezes,
which blows up a market-neutral book that has no secular drift to cushion it.

### Long-only (long top-N, no shorts) vs the beta baseline

| config | Sharpe | HAC p | boot CI | max DD |
|--------|-------:|------:|:-------:|-------:|
| lb=720 top2 | +0.95 | 0.042 | [-0.09,+1.94] | **-86%** |
| lb=720 top3 | +0.79 | 0.086 | [-0.25,+1.85] | -84% |
| lb=336 top3 | +0.75 | 0.094 | [-0.21,+1.76] | -84% |
| **EW buy & hold** | **+0.88** | **0.043** | **[-0.03,+1.88]** | (basket) |

## Findings

1. **Dollar-neutral XSMOM is refuted.** Not significant at any lookback (best
   p=0.17), with catastrophic 73–85% drawdowns. Momentum *selection* across
   crypto assets does not produce market-neutral alpha that survives the toxic
   short leg.

2. **Long-only XSMOM is just beta, not selection.** Its best config (lb=720 top2,
   Sharpe 0.95) is **statistically indistinguishable from equal-weight buy & hold**
   (Sharpe 0.88) — both sit at HAC p≈0.04 with a bootstrap CI that *includes
   zero*, i.e. neither even clears the strict two-condition gate. Picking the
   top-2 momentum names adds ~0.07 Sharpe over holding the whole basket while
   concentrating risk into a -86% drawdown. There is no robust selection edge;
   the apparent significance is the crypto bull-market beta that the basket
   already has.

3. **The contrast with TSMOM is the lesson.** TSMOM at the same cadence clears
   the gate on the pooled book (HAC p=0.008) with a **-19%** drawdown, because it
   vol-targets and can go flat or short the *whole* trend — genuine *timing*
   alpha. XSMOM stays fully invested (gross 1–2×), eats the full -85% crypto
   drawdown, and its cross-sectional *selection* carries no significant edge.
   Timing the trend works on crypto; ranking names against each other does not.

## Verdict

**XSMOM is refuted** — dollar-neutral is insignificant with disqualifying
drawdowns, and long-only is indistinguishable from buy & hold. It joins
funding-arb and stat-arb in the refuted column; TSMOM (time-series, vol-targeted,
daily-rebalanced) remains the one survivor. The machinery is correct and tested
(`tests/test_xsmom.py`) — the failure is economic, not a bug — so the module is
kept as a measured-negative result and a building block for future work (e.g. a
long-only momentum tilt *with* a trend/vol overlay to cap the drawdown).

_All statistics emitted in-process; bootstrap seeded for reproducibility. Funding
modelled as a conservative two-sided drag (upper bound)._
