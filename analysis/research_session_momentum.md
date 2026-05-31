# R4: Session / Overnight Momentum (Asia / EU / US UTC) — REFUTED

**Question.** Crypto trades 24/7 but participation rotates across UTC sessions
(Asia 00–08, EU 08–16, US 16–24). Does session-level momentum predict returns
differently by session, and is any of it tradable?

**Method.** 8h session blocks per asset. (A) HAC regression of next-session and
same-session-next-day returns on the prior session return. (B) Validated TSMOM
hourly net-return Sharpe split by session. (C) Tradable session signals net of
10.5bp with a 6-month OOS holdout and per-year breakdown.

## Results

**(A) Predictability.** Next-session continuation is null (best: EU t=1.85,
p=0.065). But **same-session next-day returns mean-revert significantly**:

| session | next-day autocorr β | HAC t | p |
|---|---|---|---|
| ASIA | −0.094 | **−3.88** | 0.000 |
| EU | −0.064 | −2.40 | 0.016 |
| US | −0.013 | −0.65 | 0.515 |

**(B) TSMOM session concentration (descriptive).** The validated book's edge sits
in Asia (Sharpe 1.94, t=2.57) and US (1.68, t=2.28); EU is weak (0.57, t=0.82) —
but all three sessions have positive mean, so there is nothing to gate out.

**(C) Tradable same-session-next-day contrarian** (short if prior same-session up):

| | gross Sharpe | net IS | net OOS |
|---|---|---|---|
| BTC ASIA | +1.15 | −1.00 | −3.43 |
| ETH ASIA | +1.88 | +0.25 | −1.67 |
| BTC EU | +1.79 | −0.23 | −0.19 |
| SOL EU | +1.54 | +0.48 | −0.16 |

Every asset/session combination is **negative net OOS**, and the gross edge is
concentrated in 2021 (e.g. ETH ASIA 2021:+3.3 → 2024:−4.8 → 2026:−2.4).

## Verdict: REFUTED

The Asia/EU same-session next-day reversal is a genuine statistical effect
(HAC t up to −3.88) with a real ~1–2 gross Sharpe, but it is **destroyed by
transaction costs** — capturing it requires flipping the book every 8h block,
and the 10.5bp round-trip exceeds the per-block edge. It is also **not
OOS-robust** (all combinations negative OOS) and front-loaded into 2021. The
TSMOM session concentration is descriptive only and offers no gate (all sessions
positive-mean). No tradable session/overnight alpha. No integration.
