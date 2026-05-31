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

## Extended studies (R6–R11) — all refuted

| # | Hypothesis | Result | Key number |
|---|---|---|---|
| R6 | Long/short asymmetry (go long-only?) | **REFUTED** | long-only IS 1.75 but OOS −1.34; short sleeve = essential regime hedge |
| R7 | Momentum-conviction sizing (tanh/clip z) | **REFUTED** | all variants lower IS Sharpe, Δt −2.0..−2.95; binary sign wins |
| R8 | Correlation-regime de-gross | **REFUTED** | strongest pattern (Sh 2.74→0.35) but overlay OOS-neutral |
| R9 | Volume-confirmed momentum | **REFUTED** | elevated-vol Sh 1.3 vs quiet 0.7 but overlays don't help |
| R10 | Downside-vol (semivariance) targeting | **REFUTED** | disguised leverage; MaxDD −25% vs −18%, fails OOS |
| R11 | Correlation-conditional leverage-UP | **REFUTED** | IS Δt +2.26 significant but OOS Δt −1.24 (p=0.21) — settles R8 |

**The dominant failure mode across R1/R5/R8/R9/R11:** a regime conditioner shows
a real in-sample Sharpe gradient, but the low-Sharpe regimes are still
*positive-mean*, so de-weighting them forfeits EV, and even the EV-adding version
(R11 lever-up) fails to carry out-of-sample because causal regime identification
lags. **R6/R7/R10 failure mode:** the baseline's binary-sign + inverse-total-vol
sizing is already near-optimal; "smarter" sizing either adds noise (R7), removes
a hedge (R6), or sneaks in leverage (R10). Net: the deployed TSMOM book is robust
and none of 11 combination overlays earns OOS integration.

## Orthogonal-sleeve studies (R12–R13) — all refuted

| # | Hypothesis | Result | Key number |
|---|---|---|---|
| R12 | Funding-carry diversifier sleeve | **REFUTED** | funding→ret p=0.69; carry sleeve standalone Sharpe −0.55 (short-bet artifact) |
| R13 | Market-neutral residual momentum | **REFUTED** | beta hedged (corr 0.07) but residual Sharpe 0.21 (p=0.64); momentum IS the market factor |

After 13 studies the verdict is uniform: **no combination, regime overlay, sizing
refinement, or orthogonal sleeve earns out-of-sample integration.** The deployed
TSMOM book (sign × inverse-total-vol, daily, symmetric long/short, equal-weight
3-asset) is robust and already captures the one real edge — the shared
trend/market factor. Every "improvement" either forfeits positive EV from a
weak-but-positive regime, sneaks in leverage, removes a hedge, or harvests noise.

## Execution refinement (R14)

| # | Hypothesis | Result | Key number |
|---|---|---|---|
| R14 | No-trade band (cut turnover cost) | **no robust gain** | turnover already tiny (0.0028/bar); best band insignificant (Δt +1.19), non-monotone |

## Options-derived signal (R15)

| # | Hypothesis | Result | Key number |
|---|---|---|---|
| R15 | Variance risk premium (IV−RV) | **REFUTED** | VRP→ret p=0.64; tilt full-sample HAC t=1.52 (p=0.13) despite OOS +2.38 — fails p<0.05 gate |

**Session total: 15 studies, 0 integrations.** The deployed TSMOM book (binary
sign × inverse-total-vol, daily rebalance, symmetric long/short, equal-weight
BTC/ETH/SOL) is confirmed robust and already captures the one real edge — the
shared crypto trend/market factor. The only signal worth a future re-look is VRP
(R15), pending a longer options-data history.

## R16 — VRP adversarial deep-dive

| # | Hypothesis | Result | Key number |
|---|---|---|---|
| R16 | VRP tilt robustness (settle R15) | **DEFINITIVELY REFUTED** | full Sharpe CI [−0.16,1.50] straddles 0; 76% of OOS PnL from 5 days |

**Final: 16 studies, 0 integrations.** Every candidate — regime overlays (R1,R3,
R5,R8,R9,R11), sizing refinements (R7,R10), structural/sleeve ideas (R2,R4,R6,R12,
R13), execution (R14), and options-derived signals (R15,R16) — fails the OOS-net
discipline. The deployed TSMOM book is robust and already harvests the one real
edge (the shared crypto trend factor). The single OOS-alive signal (VRP) was
shown to be 5-day tail luck. Recommend no changes to the live book.

## Robustness / overfitting audit (R17–R18)

| # | Study | Result | Key number |
|---|---|---|---|
| R17 | Lookback ensemble vs single-720 | **overfit caution** | lb=720 (1.36) is an isolated peak; neighbours 360/540/1080 = 0.39/0.58/0.45; blend 0.79 |
| R18 | vol_window & rebalance sensitivity | **robust plateaus** | vol_window 168-720 → 1.27-1.37; rebalance 12-24 → 1.36-1.38; overfit is lookback-only |

**Deployment takeaway (R17+R18):** the overfitting exposure is isolated to the
single lookback=720 choice (a sharp peak), while the vol-targeting and rebalance
machinery are robust plateaus. Keep the config but **size the live book below its
backtest Sharpe — plan for ≈0.6–0.8, not 1.36** — reinforcing the prior
overfitting audit's "size below backtest" guidance.

## Late studies (R19-R20)

| # | Study | Result | Key number |
|---|---|---|---|
| R19 | Trend-age / momentum-decay | **REFUTED** | old trends (>740h) Sharpe 0.59 vs 1.45 mid-young, but skip-old OOS-neutral (p=0.94) |
| R20 | Asset-weighting (equal vs inv-vol) | **REFUTED** | equal-weight best; inverse-vol redundant (sleeves already vol-targeted), p=0.55 |

**Session final tally: 20 studies, 0 OOS integrations.** Comprehensive negative
result. The deployed equal-weight TSMOM book (sign x inverse-total-vol, lb=720,
vol_window=336, daily rebalance, symmetric L/S, BTC/ETH/SOL) is confirmed robust
and correctly specified; its one real edge is the shared crypto trend factor.
Overfitting is isolated to the lookback choice (R17/R18) -> size live below
backtest Sharpe (~0.6-0.8). No live-book changes recommended.

## Frequency, seasonality & combination (R21-R23)

| # | Study | Result | Key number |
|---|---|---|---|
| R21 | Multi-timeframe momentum | **1h confirmed** | 4h=1.05, 12h=1.24 both below 1h=1.36 |
| R22 | Calendar seasonality | **REFUTED** | no sig-negative bucket; Wed/Sep fail multiple-testing |
| R23 | Multi-factor composite (combination) | **REFUTED** | monotone degradation; FULL 1.36->1.17, OOS Δt -1.27 |

**FINAL — 23 studies, 0 OOS integrations.** The mission's core "signal
combinations" question is answered definitively: the available regime factors
yield no alpha individually or combined (R23). The deployed unconditional
equal-weight TSMOM book (sign x inverse-total-vol, lb=720, vw=336, daily, L/S,
BTC/ETH/SOL) is robust and correctly specified; its edge is the shared crypto
trend factor. Overfitting localised to the lookback choice (R17/R18) -> size live
below backtest Sharpe (~0.6-0.8). 1h is the right frequency (R21). Recommend NO
changes to the live book.
