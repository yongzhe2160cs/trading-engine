# R22: Calendar Seasonality of TSMOM Returns — REFUTED

**Question.** Does the deployed book's net-return stream have exploitable calendar
structure (day-of-week, turn-of-month, month-of-year) — a bucket worth sitting out?

**Method.** Descriptive mean + HAC t per bucket on the pooled net returns; a
filter would need a *significantly negative* bucket. (Weekend effect already
refuted at raw-return level.)

## Results

- **Day-of-week:** Wednesday +0.65 bp (t=2.64) is the standout; no day is
  significantly negative (Tue −0.14, t=−0.64).
- **Turn-of-month (1–3 & 28–31):** +0.03 bp (t=0.19) ≈ flat; mid-month (4–27)
  +0.33 bp (t=3.39). The book earns mid-month, but turn-of-month is *flat, not
  negative*.
- **Month-of-year:** Sep is the only negative (−0.37 bp, Sharpe −2.21, t=−1.51,
  insignificant); Oct/Nov strongest (~+0.6 bp, t≈1.97).

## Verdict: REFUTED

No exploitable calendar seasonality. The Wednesday (t=2.64) and September
(t=−1.51) effects **do not survive multiple-testing** correction across 7 days /
12 months, and there is **no significantly-negative bucket** to sit out —
turn-of-month and quiet months are ~flat, not short opportunities, so the
EV-forfeit problem applies once more. Consistent with the prior weekend-effect
refutation. No integration.
