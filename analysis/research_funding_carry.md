# R12: Funding-Carry as Orthogonal Sleeve / Diversifier — REFUTED

**Question.** Funding is mean-positive (~12%/yr, longs pay shorts). (A) Does
funding predict forward price returns (sentiment)? (B) Can a funding-carry return
stream *diversify* the TSMOM book (the untested angle vs the already-refuted
funding-arb and funding-sentiment work)?

**Method.** 8h funding (2020–2026) aligned to hourly bars. (A) HAC regression of
forward-8h return on funding at settlement bars. (B) Directional carry sleeve
(short when funding>0 to collect, long when <0), measuring standalone Sharpe,
correlation to TSMOM, and the combined-book Sharpe at carry weights w. 6-month OOS.

## Results

**(A)** Funding → forward-8h return: β = −0.43, HAC t = −0.39, **p = 0.69**
(n=17769). No predictive power — re-confirms the prior funding-sentiment refutation.

**(B)** Directional carry sleeve:
- standalone Sharpe: FULL **−0.549**, IS **−0.660**, OOS +1.244
- corr(carry, TSMOM) = −0.228

| carry weight w | FULL | IS | OOS |
|---|---|---|---|
| 0.0 (TSMOM only) | 1.360 | 1.538 | −0.339 |
| 0.25 | 0.662 | 0.691 | +0.346 |
| 0.5 | 0.142 | 0.097 | +0.764 |
| 1.0 | −0.207 | −0.289 | +1.053 |

## Verdict: REFUTED

The combined book's OOS Sharpe *rises* with carry weight, which looks like
diversification — but it is an **artifact**. The carry sleeve has **negative
standalone FULL and IS Sharpe** (−0.55 / −0.66): funding (~12%/yr) is dwarfed by
price vol (~80%/yr), so a non-delta-hedged carry sleeve is just a **short-biased
price bet**, not isolated carry. Its −0.23 correlation to (long-biased) TSMOM and
its +1.24 OOS Sharpe both come from it being directionally short during a
down-trending OOS window — luck of one regime, not a harvestable edge. A genuine
diversifier needs a *positive* standalone Sharpe; this one loses money on average
and the IS evidence (−0.66) would correctly reject it before the OOS pop is even
observable. Delta-hedged carry (the funding arb) is separately refuted. No
integration.
