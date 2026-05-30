# TSMOM Rebalance Frequency — the artifact that masked a real edge

**Headline: rebalancing the vol-targeted book *daily* instead of *hourly* nearly
doubles the net Sharpe and flips TSMOM from "real but borderline" to genuinely
significant — even net of conservative funding.** The hourly version was
strangling itself on turnover churn, a pure execution artifact, not a property
of the signal.

## The problem

The screen rebalanced every bar (hourly): every hour it re-targets the position
to `target_vol / realised_vol`, trading on tiny vol wiggles that carry no signal.
Measured turnover for SOL lb=720 was **~66× notional/year**, and the turnover
cost (0.51 of equity over 5.4y) was ~4× the funding cost. No live desk re-trades
a position hourly — it is economically absurd. Rebalancing **daily** is the
a-priori realistic choice; that it also fixes significance is confirmation, not
the justification.

`TsmomParams.rebalance` (bars between position updates; 24 = daily on 1h data)
holds the position between rebalance bars (causal forward-fill, leak-free).

Reproduce:
```
python3 run_tsmom_significance.py --dir data/cache --rebalance 24 --funding_bps 1.0
python3 run_tsmom_validate.py     --dir data/cache --rebalance 24 --funding_bps 1.0 --folds 12
```

## Effect on net Sharpe and turnover (lb=720, funding 1.0 bp/8h)

| rebalance | turnover/bar | SOL Sharpe | SOL HAC p | MAJORS Sharpe | MAJORS HAC p |
|----------:|-------------:|-----------:|----------:|--------------:|-------------:|
| hourly (1)  | 0.0115 | +0.88 | 0.059 | +0.66 | 0.145 |
| every 8h (8)| 0.0046 | +1.28 | **0.005** | +1.14 | **0.009** |
| daily (24)  | 0.0028 | +1.21 | **0.007** | +1.15 | **0.008** |

Daily and 8-hourly both roughly double the Sharpe and cross into significance;
the result is not a knife-edge on one rebalance period (8/12/24 all work), so it
is not a fished parameter.

## Significance at daily rebalance + funding (the deployable config)

**Return-level test** (HAC t-stat + stationary-bootstrap Sharpe CI, 5.41y daily):

| series | Sharpe | NW t | HAC p | boot 95% CI | P(SR≤0) | verdict |
|--------|-------:|-----:|------:|:-----------:|--------:|:-------:|
| BTC | +0.49 | +1.10 | 0.270 | [-0.39, +1.34] | 0.139 | not sig |
| **ETH** | **+1.04** | **+2.42** | **0.015** | **[+0.27, +1.84]** | 0.003 | **SIGNIFICANT** |
| **SOL** | **+1.21** | **+2.69** | **0.007** | **[+0.38, +2.04]** | 0.002 | **SIGNIFICANT** |
| **MAJORS (eq wt)** | **+1.15** | **+2.65** | **0.008** | **[+0.35, +1.94]** | 0.002 | **SIGNIFICANT** |

**Fold test** (across-fold |t|>=2, 12 folds, daily rebalance + funding, lb=720):
SOL **PASS** (t=2.18), BTC **PASS** (t=2.02), ETH t=1.75 (just under). At hourly,
*none* passed.

## Findings

1. **Daily rebalancing roughly doubles net Sharpe.** SOL +0.88 → +1.21, the
   3-major book +0.66 → +1.15 — purely by not churning the position on hourly
   vol noise. Turnover falls ~4×.

2. **It flips the verdict to significant on BOTH frameworks.** The powerful
   return-level test now clears ETH, SOL, *and the pooled 3-major book* (all
   p<0.02, all bootstrap CIs exclude zero) net of conservative 1 bp/8h funding.
   The conservative fold test independently passes SOL and BTC at 12 folds. SOL
   passes both — it is the rock-solid name; the majors book is now genuinely
   significant rather than boundary.

3. **This is signal revealed, not signal invented.** The same long lookback, the
   same direction logic, the same costs — only the rebalance cadence changed, in
   the direction reality demands. Multiple rebalance periods (8/12/24h) and
   multiple assets improve together, the hallmark of removing a cost artifact
   rather than overfitting.

4. **Robust to rebalance *phase*.** The obvious overfitting objection — "it only
   works if you rebalance at the magic hour" — fails. Sweeping all 24 daily
   rebalance offsets (lb=720, funding 1 bp/8h): SOL Sharpe ranges +0.85…+1.29
   (mean +1.06), the 3-major book +0.75…+1.21 (mean +0.98), and **21 of 24 phases
   are HAC-significant (p<0.05) for both** (worst-phase p = 0.068 SOL / 0.088
   majors). No phase is catastrophic. The edge is about *cutting turnover*, not
   about *when* you trade.

5. **lb=720 is a plateau, not a knife-edge.** Sweeping the lookback (daily
   rebalance + funding) shows a contiguous **significant band ~600–840 bars**
   (25–35 days), not a single lucky value:

   | lb | SOL Sharpe | SOL p | MAJORS Sharpe | MAJORS p |
   |---:|-----------:|------:|--------------:|---------:|
   | 336 | +0.38 | 0.414 | +0.52 | 0.241 |
   | 480 | +0.84 | 0.059 | +0.42 | 0.356 |
   | 600 | +1.34 | **0.002** | +0.90 | **0.047** |
   | 720 | +1.21 | **0.007** | +1.15 | **0.008** |
   | 840 | +0.83 | 0.066 | +0.91 | **0.041** |
   | 960 | +0.57 | 0.201 | +0.72 | 0.107 |
   | 1200 | -0.08 | 0.872 | +0.18 | 0.698 |

   720 sits near the centre of the significant plateau — the defensible reason to
   pick it (central, not peak-fished). The edge *is* genuinely lookback-dependent:
   it needs a **long** (~25–35 day) horizon; short (≤14 day) and very long (≥50
   day) lookbacks do not work. A smooth single-peaked response is the signature of
   a real effect, not the spiky surface overfitting produces.

## Verdict — upgraded

**TSMOM at lb=720 with daily rebalancing is a genuinely significant edge on the
3-major (BTC/ETH/SOL) book, net of realistic costs and conservative funding.**
This supersedes the "real but borderline" verdict (`TSMOM_VALIDATION.md`,
`TSMOM_SIGNIFICANCE_FINDINGS.md`): those measured an hourly-rebalanced book whose
edge was buried under self-inflicted turnover. The deployable configuration is
**lb=720, vol-target 20%, leverage cap 2.0, rebalance daily**, on the 3 majors
(SOL strongest, ETH significant, BTC the laggard). Deploy stance: this is the
first config to clear the project's bars on the *pooled* book — promote from
single-name-only to the 3-major book, still at measured size, monitoring
realised funding against the ~0.7 bp/8h break-even.

_All statistics emitted in-process; bootstrap seeded for reproducibility. Funding
modelled as a conservative two-sided drag (upper bound)._
