# R14: No-Trade Band (Turnover-Cost Reduction) — no robust improvement

**Question.** Not an alpha overlay but an execution refinement: the
daily-rebalanced book re-trades each day as the vol-target weight drifts, even
when the signal barely moved. A no-trade band (hold unless the new target differs
from the held position by more than `band` weight units) cuts turnover and the
10.5bp round-trip cost. If the signal is persistent, near-free net-Sharpe.

**Method.** Apply the band sequentially/causally on the rebalance grid; sweep
band widths vs band=0 baseline; net Sharpe IS/OOS, avg turnover, cost drag, HAC t
on the OOS return difference. 6-month OOS.

## Results

| band | FULL | IS | OOS | avg turn | cost drag | OOS Δt |
|---|---|---|---|---|---|---|
| 0.00 | 1.360 | 1.538 | −0.339 | 0.0028 | 0.411 | — |
| 0.02 | 1.346 | 1.520 | −0.314 | 0.0027 | 0.396 | +0.91 |
| 0.05 | 1.319 | 1.491 | −0.333 | 0.0026 | 0.384 | +0.05 |
| 0.10 | 1.376 | 1.536 | −0.137 | 0.0025 | 0.370 | +1.19 |
| 0.15 | 1.267 | 1.412 | −0.176 | 0.0024 | 0.362 | +0.62 |
| 0.25 | 1.142 | 1.273 | −0.063 | 0.0023 | 0.341 | +0.82 |

## Verdict: no robust improvement (do not adopt)

The deployed book's turnover is **already very low** (avg 0.0028/bar) because the
daily-rebalance throttle plus the slow 720h signal rarely move the target much —
so there is little cost to recover (cost drag only falls 0.411→0.341 even at the
widest band, while signal staleness rises). The best-looking band (0.10: FULL
1.376, OOS −0.137) is **insignificant** (OOS Δt +1.19, p≈0.23) and the Sharpe
response is **non-monotone** in band width (0.05 and 0.15 are *worse* than
baseline) — the signature of noise, not a robust cost→Sharpe gain. Picking 0.10
would be overfitting. No net-Sharpe case for adding the complexity; the existing
daily throttle is sufficient. (A band ≤0.05 is harmless if lower turnover is
wanted for purely operational reasons, but buys no Sharpe.)
