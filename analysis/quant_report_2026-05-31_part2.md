# Quant Deep-Dive Part 2 — Serial Dependence & Diversification (2026-05-31)

Companion to `quant_report_<date>.md`. Same deployed pooled BTC/ETH/SOL 1h TSMOM book; reads the cached per-bar net-return series. Analyst: Session-12.

- **Sample:** 2021-01-01 → 2026-05-29 (47,382 bars)

## 7. Variance-ratio test — residual serial dependence in the P&L

Tests whether the *strategy return stream itself* still trends or mean-reverts (exploitable by a meta-overlay). VR≈1 → random walk; |z|>1.96 → 5% significant.

| horizon q (bars) | VR(q) | z* | reading |
|---|---|---|---|
| 2 (2h) | 0.986 | -1.12 | random walk |
| 4 (4h) | 0.979 | -1.02 | random walk |
| 8 (8h) | 0.984 | -0.60 | random walk |
| 24 (1d) | 0.995 | -0.11 | random walk |
| 48 (2d) | 0.977 | -0.42 | random walk |
| 168 (1w) | 1.028 | 0.31 | random walk |

**Read:** at the daily horizon VR(24)=0.995 (z*=-0.11). No significant residual dependence — the daily-rebalance cadence has already harvested the autocorrelation; a meta-momentum overlay on the P&L would not add edge.

## 8. Monthly return distribution

| metric | value |
|---|---|
| # months | 65 |
| % positive months | 58.5% |
| Mean / median month | 1.91% / 1.51% |
| Best month | 12.4% (2024-11) |
| Worst month | -7.3% (2024-01) |
| Monthly Sharpe (×√12) | 1.382 |
| Best:worst magnitude ratio | 1.69 |

Last 6 months:

| month | return |
|---|---|
| 2025-12 | -2.6% |
| 2026-01 | -2.7% |
| 2026-02 | +5.2% |
| 2026-03 | -3.7% |
| 2026-04 | -5.3% |
| 2026-05 | +4.6% |

**Read:** 58% of months positive with a best:worst magnitude ratio of 1.69 — the right-skew from the bar level survives to monthly horizon (winners outsize losers).

## 9. Cross-sleeve correlation & diversification

Pairwise correlation of per-bar sleeve returns:

| | BTC | ETH | SOL |
|---|---|---|---|
| **BTC** | 1.00 | 0.55 | 0.40 |
| **ETH** | 0.55 | 1.00 | 0.44 |
| **SOL** | 0.40 | 0.44 | 1.00 |

| metric | value |
|---|---|
| Avg pairwise correlation | 0.466 |
| Diversification ratio (eq-wt) | 1.246 |
| Vol reduction vs avg sleeve | 19.8% |

**Read:** the three TSMOM sleeves run at **0.466** average pairwise correlation, giving a diversification ratio of 1.246 and cutting book vol ~20% below the average single sleeve. This is the structural reason pooled Sharpe (1.35) clears every single-sleeve Sharpe (BTC 0.70 / ETH 1.23 / SOL 1.31) — diversification, not any one asset, carries the book.
