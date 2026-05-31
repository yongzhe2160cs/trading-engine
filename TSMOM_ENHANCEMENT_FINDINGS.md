# TSMOM Signal-Enhancement Findings

**Question:** can the TSMOM *signal* be improved beyond the locked deployable
baseline (lb=720, vw=336, vol-target 20%, leverage cap 1.0, daily rebalance, 3
majors, net of conservative funding)?

**Method:** four pre-registered, economically-motivated enhancement families, each
implemented as a clean toggleable knob on `TsmomParams` that reduces bit-for-bit to
the baseline at its identity setting. Every variant is judged on the **same battery
that validated the baseline** — return-level HAC (Newey-West) p, stationary-bootstrap
95% Sharpe CI, SOL across-fold |t|, and a recent-12-month OOS holdout — PLUS a
decisive **paired incremental HAC test** on the `(variant − baseline)` daily return
series. Pre-registering a small fixed set per family (no grid search) plus requiring
the *incremental* series to be significant guards against multiple-comparison fishing.

**Keep rule:** clear the deploy gate (book HAC p<0.05 AND boot CI>0 AND SOL fold
|t|≥2) **AND** the paired incremental series is HAC-significant and positive.

Harness: `run_tsmom_enhance_compare.py`. Mechanics locked by
`tests/test_tsmom_enhancements.py`. Baseline: Sharpe **+1.14**, HAC **p=0.008**,
boot CI **[+0.35, +1.91]**, SOL fold **t=2.18**, maxDD **−17.7%**, 1975 daily obs.

## Result: NONE kept — the baseline signal is already well-specified

| variant | Sharpe | HAC p | maxDD | OOS Sh | SOL t | gate | incr bp/day | incr t | incr p | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| **baseline (deploy)** | +1.14 | 0.008 | −17.7% | +0.39 | 2.18 | PASS | — | — | — | baseline |
| decay hl=180 | +0.87 | 0.045 | −15.4% | +0.39 | 1.74 | fail | −1.23 | −0.87 | 0.385 | refuted |
| decay hl=360 | +0.98 | 0.029 | −17.6% | +0.58 | 1.80 | fail | −0.72 | −0.68 | 0.496 | refuted |
| decay hl=720 | +1.11 | 0.013 | −18.7% | +0.43 | 2.16 | PASS | −0.10 | −0.13 | 0.895 | refuted |
| skip=24 (1d) | +0.58 | 0.206 | −23.1% | −0.33 | 1.84 | fail | −2.64 | **−2.44** | **0.015** | refuted (harmful) |
| skip=48 (2d) | +0.61 | 0.181 | −19.7% | −0.52 | 2.13 | fail | −2.46 | **−2.27** | **0.023** | refuted (harmful) |
| skip=168 (7d) | −0.17 | 0.712 | −40.5% | −1.73 | 0.11 | fail | −6.06 | **−3.07** | **0.002** | refuted (harmful) |
| multiscale 1h/4h/1d | +1.15 | 0.008 | −18.6% | +0.40 | 2.19 | PASS | +0.21 | +1.83 | 0.067 | refuted (neutral) |
| multiscale 1h/1d | +1.15 | 0.008 | −18.6% | +0.38 | 2.20 | PASS | +0.21 | +1.53 | 0.126 | refuted (neutral) |
| skip=48 + decay hl=360 | +0.74 | 0.099 | −21.1% | +0.47 | 1.26 | fail | −1.80 | −1.52 | 0.127 | refuted |
| regime IV (derisk) | +1.12 | 0.011 | −20.8% | +0.40 | 2.18 | PASS | +1.00 | +1.77 | 0.076 | refuted (neutral) |
| regime IV (tilt) | +1.10 | 0.009 | −17.3% | +0.50 | 2.18 | PASS | −0.13 | −0.29 | 0.774 | refuted |

## Interpretation

1. **Skip-period momentum is significantly *harmful*** (incremental t = −2.4 to −3.1,
   p < 0.05 across all three skips). This is the only statistically significant
   result — and it points the wrong way. In 1h crypto the **most recent bars carry
   continuation, not reversal**: skipping them throws away the most informative part
   of the trailing-return signal. The 12-1 "skip the last month" convention from
   equities does not transfer. A genuine, useful negative.

2. **Exponential decay weighting** is neutral-to-harmful and monotone in halflife:
   the shorter the halflife (more recent-weighted), the lower the Sharpe
   (hl=180 → 0.87, hl=720 → 1.11 ≈ baseline). The plain endpoint return over the long
   720h lookback already captures the trend; up-weighting recent returns just adds
   whipsaw. Incremental never significant.

3. **Multi-scale vol targeting** is essentially neutral. The best variant (1h/4h/1d)
   nudges Sharpe +0.01 with incremental +0.21 bp/day at t=1.83 (p=0.067) — leans
   positive but does not clear the bar. Crypto realised vol is similar enough across
   1h/4h/daily sampling that the multi-scale average barely differs from the
   single-scale estimate. Not worth the extra machinery.

4. **Regime-conditional DVOL weighting** (derisk) adds +1.0 bp/day but at t=1.77
   (p=0.076) — not significant, consistent with the earlier standalone finding that
   the DVOL overlay is Sharpe-neutral on this book. Tilt is neutral/negative.

**Conclusion:** the deployed TSMOM config is left unchanged. The four knobs are kept
in the codebase as a tested, leak-free, baseline-equivalent extension so the result
is reproducible and the negative finding does not have to be re-discovered — but
none are switched on. The signal's edge lives in the long-lookback sign + realised-vol
targeting exactly as already validated; the recent-bar information that skip/decay
discard is, if anything, mildly *additive*.
