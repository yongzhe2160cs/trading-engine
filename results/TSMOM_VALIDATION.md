# TSMOM Walk-Forward Validation — real but borderline

The first TSMOM screen used one 70/30 split (ETH OOS Sharpe ~1.2) — thin evidence.
This applies the project significance bar (analysis.edge_gate.verdict_from_sharpes,
|t|>=2 across folds) via rolling walk-forward with FIXED configs (no per-fold
tuning), at 6 and 12 folds to expose stability.

Reproduce: python3 run_tsmom_validate.py --dir data/cache --folds 6  (and --folds 12)

## Results (annualised Sharpe per fold; PASS = |t|>=2)

| config | symbol | 6 folds | 12 folds |
|---|---|---|---|
| lb=336 vw=336 | BTC | FAIL (t=-2.05, 1/6) | FAIL (t=-1.22, 3/12) |
| lb=336 vw=336 | ETH | PASS (t=2.02, 4/6) | FAIL (t=0.89, 10/12) |
| lb=336 vw=336 | SOL | FAIL (t=1.26, 4/6) | FAIL (t=1.07, 8/12) |
| lb=720 vw=336 | BTC | FAIL (t=0.95, 4/6) | FAIL (t=1.48, 8/12) |
| lb=720 vw=336 | ETH | FAIL (t=1.86, 5/6) | FAIL (t=1.63, 8/12) |
| lb=720 vw=336 | SOL | PASS (t=2.21, 4/6) | PASS (t=2.18, 7/12) |

## Honest read (computed from the table above)

- **Clears |t|>=2 at 6 folds:** lb=336/ETH, lb=720/SOL.
- **Clears |t|>=2 at 12 folds:** lb=720/SOL.
- **Passes at BOTH fold counts (the robust set):** lb=720/SOL.
- **BTC** does NOT pass at either fold count — the edge is not universal across assets.

So TSMOM is clearly out of the dead category of EMA-cross/funding/stat-arb, but it
is boundary-grade: most cells sit just under |t|=2 and several flip between 6 and
12 folds (the t-ratio is dominated by fold-to-fold Sharpe variance — the 2022 bear
fold is deeply negative). The one cell that survives both fold counts is lb=720/SOL.

## Verdict: REAL BUT BORDERLINE — small size at most, keep validating

TSMOM has a genuine positive tilt and one config (lb=720/SOL) that holds across fold
counts — better than every refuted strategy. But it is not broadly robust (most
configs are fold-count-sensitive, BTC never passes), so per the LIVE_CHECKLIST
edge_gate rule it is not a full-size deploy. The pooled cross-asset portfolio is
the more promising packaging (see TSMOM_PORTFOLIO_FINDINGS.md).

_Numbers emitted in-process from the backtest, not transcribed. Supersedes any
earlier draft of this file._

