# TSMOM Walk-Forward Validation — the single-split edge does NOT clear the gate

The first TSMOM screen used one chronological 70/30 split and showed ETH OOS
Sharpe ~1.2. That is thin evidence — one cut can be lucky. This run applies the
project's standard significance bar (`analysis.edge_gate.verdict_from_sharpes`,
|t| >= 2 across folds) to TSMOM via a rolling 6-fold walk-forward with the FIXED
deployable configs (no per-fold tuning).

Reproduce: `python3 run_tsmom_validate.py --dir data/cache --folds 6`

## Results (6-fold, annualised Sharpe per fold, net of costs)

| config | symbol | verdict | mean Sharpe | t | folds positive |
|--------|--------|---------|-------------|------|----------------|
| lb=336 | BTC | FAIL | +0.19 | 0.29 | 4/6 |
| lb=336 | ETH | FAIL | +0.45 | 0.65 | 4/6 |
| lb=336 | SOL | FAIL | +0.14 | 0.20 | 3/6 |
| lb=720 | BTC | FAIL | +0.42 | 0.78 | 4/6 |
| **lb=720** | **ETH** | **FAIL** | **+0.62** | **0.99** | **5/6** |
| lb=720 | SOL | FAIL | +0.30 | 0.42 | 4/6 |

**The bar is |t| >= 2. Nothing reaches it.** ETH at lb=720 is the best of the
set — mean fold Sharpe +0.62, positive in 5 of 6 folds — but t=0.99, only about
half of what significance requires.

## Honest re-read of the TSMOM result

- The single 70/30 split's OOS Sharpe of 1.22 was **real but not representative**:
  it happened to land on a favourable recent window. Across the full history the
  per-fold Sharpe averages a much more modest +0.45 to +0.62 for ETH, with high
  fold-to-fold variance (down years like the 2022 fold are negative).
- The signal is **directionally encouraging, not statistically proven.** Every
  config has a positive mean and ETH is positive in 5/6 folds — a consistent
  *tilt* — but with only 6 folds and that much variance, we cannot reject "no
  edge" at 95%. This is exactly the failure mode edge_gate exists to catch, and
  it caught TSMOM too.
- TSMOM is still clearly **better than EMA-cross** (which was flat-to-negative and
  barely traded) and better than the two refuted strategies (funding-arb,
  stat-arb, both net-negative). But "better than refuted" is not "deployable."

## Verdict: PROMISING BUT UNPROVEN — do not deploy real size yet

ETH-lb720 TSMOM is the strongest candidate in the whole project, with a positive
edge tilt that is consistent in sign across folds. It does **not** pass the
significance gate, so per the project's own rule (`LIVE_CHECKLIST` wires
edge_gate as a hard pre-deploy gate) it must not go live as-is.

Paths to either confirm or kill it:
1. **More data / more folds** — 6 folds over 5.4y is coarse; the t-stat is
   variance-dominated. A finer fold grid or more history would tighten it.
2. **Cross-asset pooling** — TSMOM's academic edge is a *portfolio* effect across
   many assets, not a single name. Pool BTC+ETH+SOL (and more perps) into one
   vol-targeted TSMOM book and gate the *portfolio* Sharpe; diversification is
   the mechanism that historically lifts TSMOM's t-stat above 2.
3. **Tune the holding/lookback on a walk-forward** (carefully, anchored) rather
   than fixing lb=720 from a single split.

The supersedes note: this file overrides the optimistic "deployable edge"
language in `TSMOM_FINDINGS.md` — that file's per-config numbers are correct, but
its deploy recommendation should be read through this validation.
