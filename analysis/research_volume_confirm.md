# R9: Volume-Confirmed Momentum — REFUTED

**Question.** Classic TA holds that a trend backed by rising volume is more
reliable than a low-volume drift. Does conditioning TSMOM on trailing-relative
volume (current vs trailing-168h median) add alpha?

**Method.** Split pooled net returns by relative-volume quartile; test a
"confirm" overlay (full size when volume elevated, 0.5× when quiet) and a "fade"
overlay (opposite). **Multiplier evaluated only on the daily rebalance grid and
forward-filled** — a first pass that flipped it every bar churned the book and
destroyed performance via turnover (Δ t = −7.35), a pure cost artifact, not a
signal failure. Net 10.5bp, 6-month OOS.

## Results

| rel-vol quartile | n | mean bp | Sharpe | HAC t |
|---|---|---|---|---|
| Q0 (0.00–0.66) | 34997 | 0.15 | 0.960 | 1.95 |
| Q1 (0.66–0.99) | 34996 | 0.14 | 0.696 | 1.40 |
| Q2 (0.99–1.58) | 34996 | 0.32 | 1.312 | 2.65 |
| Q3 (1.58–53.9) | 34997 | 0.45 | 1.344 | 2.72 |

Descriptive: elevated volume → modestly higher Sharpe (≈1.3 vs ≈0.7–1.0).

Overlays (daily-grid multiplier):

| overlay | IS | OOS | OOS Δ t (p) |
|---|---|---|---|
| confirm (de-weight quiet) | 1.538→1.355 | −0.339→−0.672 | −1.27 (0.20) |
| fade (de-weight elevated) | 1.538→1.410 | −0.339→−0.060 | +0.45 (0.65) |

## Verdict: REFUTED

The descriptive volume→Sharpe gradient is real but weak, and conditioning on it
does not help. The "confirm" overlay — which the split predicts should help —
actually *hurts* IS and OOS, because the quiet-volume bars remain **positive-mean**
(0.14–0.15 bp); de-weighting them forfeits EV faster than the Sharpe gradient
recovers (the same EV-forfeit mechanism as R8 correlation and R1/R5 vol). The
"fade" overlay's tiny OOS improvement is insignificant (p=0.65) and points the
wrong way vs the descriptive signal — noise from reduced exposure in a weak OOS
window. No tradable volume-confirmation alpha. No integration.
