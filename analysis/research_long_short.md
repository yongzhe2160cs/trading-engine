# R6: Long/Short Asymmetry of TSMOM — long-only simplification REFUTED

**Question.** Crypto majors have strong structural up-drift; a symmetric trend
follower may earn entirely on the long side while shorts bleed. If the short
sleeve adds nothing OOS, a **long-only** book would be a deployable
simplification (no borrow/funding on shorts, no squeeze risk).

**Method.** Decompose the validated book into long-only (position clipped ≥0) and
short-only (clipped ≤0) sleeves, same vol-target sizing. Compare FULL/IS/OOS
Sharpe + per-year, and test the short sleeve's mean for significance
(HAC + stationary-bootstrap Sharpe CI). Balanced 3-asset panel, net 10.5bp,
6-month OOS holdout.

## Results

| sleeve | FULL Sh | IS Sh | OOS Sh | mean bp | HAC t | p |
|---|---|---|---|---|---|---|
| both (deployed) | 1.360 | 1.538 | −0.339 | 0.27 | 3.15 | 0.002 |
| long-only | **1.750** | **2.018** | **−1.335** | 0.32 | 3.29 | 0.001 |
| short-only | 0.481 | 0.480 | 0.496 | 0.09 | 0.89 | 0.373 |

Per-year Sharpe:

| sleeve | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|
| long | +3.27 | −1.23 | +3.47 | +1.35 | +1.56 | −1.19 |
| short | −0.14 | +1.77 | −0.46 | −1.12 | +0.98 | +0.70 |

Short sleeve standalone: ann Sharpe 0.481, HAC t 0.89, p 0.373, bootstrap-95%
[−0.558, 1.538], P(Sharpe≤0) = 0.19 — **not individually significant**.

## Verdict: REFUTED (do NOT go long-only)

Long-only has the higher in-sample Sharpe (1.75 vs 1.36) — the short sleeve
*does* dilute bull-market performance. But the two sleeves are **negatively
correlated across regimes**: shorts are the only positive contributor in 2022
(+1.77), 2025 (+0.98) and 2026 (+0.70), and the only positive OOS sleeve
(+0.50 vs long-only’s −1.34). Dropping shorts would have turned the OOS Sharpe
from −0.34 into −1.34.

So the short side is **not an alpha source** (standalone Sharpe insignificant)
but **is a regime hedge that earns its keep** — the symmetric book is correctly
specified. The asymmetry is real but cannot be timed causally (detecting
bull-vs-bear ahead of time is the unsolved problem that R1/R3 also failed). No
change to the deployed book; this rules out the long-only simplification.
