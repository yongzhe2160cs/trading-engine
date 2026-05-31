# R17: Lookback-Ensemble Robustness vs Single lb=720 — overfitting caution

**Question.** The deployed book uses a single lookback=720. Does a multi-lookback
*blend* (MOP-2012's standard de-overfitting device) match its Sharpe while being
more parameter-robust — and is lb=720 sitting on a fragile peak?

**Method.** Compare single lb ∈ {360, 540, 720, 1080} and the blend
{360,540,720,1080} (direction = mean sign across horizons), all else equal.
FULL/IS/OOS Sharpe + per-year + per-year Sharpe std. Net of cost.

## Results

| config | FULL | IS | OOS | per-year (2021→2026) |
|---|---|---|---|---|
| single lb=360 | 0.385 | 0.479 | −0.501 | +0.9 +0.5 +1.3 +0.3 −0.8 −0.2 |
| single lb=540 | 0.576 | 0.739 | −0.996 | +1.9 −0.7 +1.2 +0.1 +1.1 −0.4 |
| **single lb=720** | **1.360** | **1.538** | −0.339 | +2.5 +1.0 +2.2 +0.4 +1.5 −0.3 |
| single lb=1080 | 0.452 | 0.565 | −0.614 | +1.0 +0.1 +1.3 −0.2 +0.5 −0.8 |
| blend[360,540,720,1080] | 0.786 | 0.933 | −0.702 | +1.6 +0.3 +1.7 +0.2 +0.7 −0.4 |

## Verdict: ensemble does NOT beat single-720 — but that is the warning sign

The blend (0.786) is far *worse* than single-720 (1.360), so the ensemble is not
an improvement. But the reason is the important finding: **lb=720 is an isolated
peak** — its immediate neighbours (540→0.58, 1080→0.45, 360→0.39) earn only
~⅓–½ its Sharpe. A genuinely robust parameter sits on a smooth plateau where
neighbours perform similarly; a sharp isolated peak is a classic **overfitting
signature**, meaning the 720 headline Sharpe is optimistically biased by sample
selection. The blend's ~0.79 (or the neighbour average ~0.5) is arguably the more
honest **forward** expectation.

This does not contradict the favourable PBO from the overfitting audit (the edge
*does* generalise across CV folds, PBO 0.048) — the two coexist: the book beats
random OOS, yet the specific lookback is finely tuned. **Deployment implication
(reinforces [overfitting audit]): keep lb=720 as the validated config but size
the live book well below its backtest Sharpe — plan for ≈0.6–0.8, not 1.36.** No
config change; a sizing/expectations caution.
