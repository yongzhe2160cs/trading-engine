# Session 8 — Alpha Research Index (combinations on the TSMOM book)

Baseline = validated daily-rebalance TSMOM book (lookback=720, vol_window=336,
target_vol=0.20, max_lev=1.0, rebalance=24) pooled over BTC/ETH/SOL 1h, 2021-01
to 2026-05 (≈5.4y). Full-sample pooled Sharpe **1.36**; last-6-month OOS Sharpe
**−0.33** (a weak-for-trend holdout, common to every overlay tested below).

Discipline: every tradable claim required p<0.05 (Newey-West HAC) AND OOS Sharpe
> baseline on a 6-month holdout, with causal (expanding-window / forward-filter)
conditioning — no full-sample look-ahead.

| # | Hypothesis | Result | Key number |
|---|---|---|---|
| R1 | TSMOM × vol-regime interaction | **REFUTED** | Sharpe flat across vol quartiles; de-risk overlay OOS Δ −0.05 (p=0.73) |
| R2 | Cross-asset BTC→ETH/SOL spillover | **REFUTED** | SOL reversal real (t=−2.6) but gross Sharpe 0.66, eaten by cost, 2021-only |
| R3 | HMM trend/mean-revert gating | **REFUTED** | Gating halves IS Sharpe (1.54→0.92), OOS −3.08; horizon mismatch |
| R4 | Session / overnight momentum | **REFUTED** | Asia next-day reversal real (t=−3.88) but negative net OOS for all 9 combos |
| R5 | Vol-of-vol de-risk | **REFUTED** | Regression p=0.094; overlay +0.05 IS / −0.19 OOS (overfit) |

## Cross-cutting conclusions
- **Inverse-vol position sizing is doing more than expected.** R1 and R5 both
  show only a faint Sharpe decline in the highest vol / vol-of-vol quartile, and
  in both cases a de-risk overlay is a pure in-sample overfit that degrades OOS.
  The existing vol-targeting already absorbs vol-regime and vol-stability effects.
- **Real statistical effects ≠ tradable alpha.** R2 (SOL reversal, t=−2.6) and
  R4 (Asia next-day reversal, t=−3.88) are genuinely significant but (a) need
  high-frequency rebalancing whose cost exceeds the edge, and (b) are
  concentrated in 2021 and die OOS. HAC significance on 47k overlapping bars
  flags economically trivial effects.
- **Don't out-resolve the signal's horizon.** R3 fails because a 48h regime
  classifier flattens the book during chop *inside* an intact 720h trend.
- Per-detail findings in `analysis/research_<topic>.md`. Reusable harness +
  studies under `analysis/research/`.
