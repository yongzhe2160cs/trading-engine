# R2: Cross-Asset Momentum Spillover (BTC → ETH/SOL) — REFUTED

**Question.** Does BTC's trailing return predict ETH/SOL returns 1–4h later,
beyond the target's own momentum (i.e. genuine lead-lag, not shared beta)?

**Method.** HAC lead-lag regressions of target forward-h return on BTC
trailing-L return, controlling for the target's own trailing-L return (BTC
momentum partialled out of own momentum). Lookbacks L∈{1,4,24}h, leads
h∈{1,2,3,4}h. Then a tradable lead signal with a 6-month OOS holdout and a
per-year gross breakdown.

## Results

**ETH:** no significant BTC spillover at any (L, h) — all |HAC t| < 1.8, p > 0.07.

**SOL:** BTC momentum betas are **significantly negative** (a *reversal*
spillover) — e.g. L=24: t = −2.6, p ≈ 0.009 across all leads; L=4: t ≈ −2.4.
High BTC momentum predicts *lower* subsequent SOL returns.

But the effect is economically negligible and not tradable:

| signal | gross Sharpe | net IS | net OOS | per-year gross |
|---|---|---|---|---|
| SOL contrarian L=24 (hourly) | **+0.66** | −0.81 | −3.63 | only 2021 +1.0, all else < 0 |
| ETH contrarian L=24 (hourly) | +0.14 | −2.11 | −4.24 | all years < 0 |

Capturing the reversal needs hourly rebalancing (turnover ≈ 0.20/bar); the
10.5bp round-trip cost turns the +0.66 gross Sharpe into −0.81 net. The
continuation form (relevant to a momentum book) is insignificant for ETH and
the wrong sign for SOL.

## Verdict: REFUTED

The SOL negative-spillover betas are statistically real but a **2021 artifact**
(only that year is positive gross) with a best-case gross Sharpe of 0.66 that is
entirely consumed by the transaction costs required to harvest it. ETH shows no
spillover whatsoever. No tradable cross-asset lead-lag alpha. No integration.
