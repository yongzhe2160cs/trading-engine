# R25: Forward-Vol Targeting (DVOL IV Blend) — REFUTED

**Question.** Baseline TSMOM uses backward-looking realized vol for sizing.
DVOL (Deribit implied vol) is forward-looking. Does blending IV into
weight = target_vol/(α·IV + (1-α)·RV) improve the vol estimate → better OOS
risk-adjusted returns? (BTC/ETH only; SOL baseline unchanged.)

**Method.** Sweep blend weight α ∈ {0, 0.25, 0.5, 0.75, 1.0}. FULL/IS/OOS
Sharpe + HAC t on OOS per-bar return delta vs baseline. Net 10.5bp, 6-mo OOS.

## Results

| α(IV) | FULL | IS | OOS | OOS Δt |
|---|---|---|---|---|
| 0.00 (baseline RV) | 1.360 | 1.538 | −0.339 | — |
| 0.25 | 1.314 | 1.490 | −0.313 | +0.59 |
| 0.50 | 1.295 | 1.469 | −0.285 | +0.64 |
| 0.75 | 1.274 | 1.445 | −0.255 | +0.68 |
| 1.00 (pure IV) | 1.252 | 1.419 | **−0.222** | +0.72 |

## Verdict: REFUTED

The OOS improvement is monotone (−0.34→−0.22) and directionally consistent with
IV being a better forward-risk forecast — but the effect is **not significant**
(Δt = 0.72 at best; need >1.96 for 5%). FULL and IS Sharpe decline monotonically
as IV weight rises, suggesting IV is **over-reactive** in vol-spike regimes:
when IV spikes the model shrinks position, missing the subsequent trend/recovery.
The partial-alpha SOL limitation also mutes the result. Consistent with the prior
finding "DVOL real but Sharpe-neutral." No integration.
