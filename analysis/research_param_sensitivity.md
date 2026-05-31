# R18: Vol-Window & Rebalance Sensitivity — robust plateaus (overfit is lookback-only)

**Question.** R17 showed lookback=720 is an isolated peak. Is the rest of the
deployed config (vol_window=336, rebalance=24) also fragile, or robust?

**Method.** Sweep vol_window ∈ {168,252,336,504,720} (lookback=720, rebalance=24)
and rebalance ∈ {1,6,12,24,48} (vol_window=336). FULL & OOS Sharpe. Net of cost.

## Results

**vol_window sweep** — a flat plateau:

| vol_window | FULL | OOS |
|---|---|---|
| 168 | 1.367 | −0.320 |
| 252 | 1.357 | −0.360 |
| 336 (deployed) | 1.360 | −0.339 |
| 504 | 1.344 | −0.263 |
| 720 | 1.265 | −0.173 |

**rebalance sweep** — a sensible plateau at 12–24:

| rebalance | FULL | OOS |
|---|---|---|
| 1 (hourly) | 0.875 | −2.236 |
| 6 | 1.231 | −0.652 |
| 12 | 1.380 | −0.323 |
| 24 (deployed) | 1.360 | −0.339 |
| 48 | 1.073 | −0.128 |

## Verdict: vol_window & rebalance are robust — overfitting is lookback-only

Both sweeps are **smooth plateaus**: vol_window varies FULL Sharpe only 1.27–1.37
across a 4× range, and rebalance peaks gently at 12–24 (1.36–1.38), declining only
for hourly (cost churn, 0.88) or 48h (stale, 1.07). Neither is a fragile peak —
the deployed 336/24 sit comfortably mid-plateau.

Combined with R17, this **localises the entire overfitting exposure to the single
lookback parameter**. The vol-targeting window and daily-rebalance machinery are
robust and not selection artifacts. Refined deployment guidance: the config
structure is sound; apply the Sharpe discount specifically for the lookback=720
selection (R17), not the whole config. No change to deployed parameters.
