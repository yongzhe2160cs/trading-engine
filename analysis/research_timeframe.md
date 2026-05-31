# R21: Multi-Timeframe Momentum (bar-frequency sweep) — 1h confirmed

**Question.** All prior work uses 1h bars (lb=720 = 30d). Does the same ~30-day
momentum edge concentrate at a coarser bar frequency (4h, 12h)?

**Method.** Resample BTC/ETH/SOL to 4h and 12h; run TSMOM with lookback scaled to
keep ~30d horizon (720/180/60 bars), vol_window ~14d, daily-equivalent rebalance,
same 10.5bp round-trip. FULL/IS/OOS Sharpe (annualised per timeframe).

## Results

| timeframe | lookback (~30d) | FULL | IS | OOS |
|---|---|---|---|---|
| **1h** | 720 | **1.360** | **1.538** | −0.339 |
| 4h | 180 | 1.051 | 1.318 | −1.517 |
| 12h | 60 | 1.241 | 1.394 | −0.194 |

## Verdict: 1h confirmed as the right base frequency

No coarser sampling beats 1h: 4h is clearly worse (1.05 FULL) and 12h is
comparable but lower (1.24). The momentum edge is **not** concentrated at a
coarser frequency — 1h captures it best. (12h's marginally less-negative OOS is
not a robust improvement given its lower FULL/IS.) Confirms the existing 1h
sampling choice; no change.
