# TSMOM Funding-Cost Sensitivity — the holding cost the screen missed

The vectorised TSMOM screen charges transaction cost only on **turnover**. That
is fine for the EMA-cross strategy (~1% in market) but wrong for TSMOM: it is a
vol-targeted book that is **~97% in market**, so it holds through every 8h
funding settlement and pays funding on the held notional — a cost the screen
ignored entirely. This quantifies it.

`strategy.tsmom` now models funding (`funding_bps` per 8h settlement, charged on
|position| at 00:00/08:00/16:00 UTC). It is a **conservative two-sided drag**:
charged whether long or short. Real funding is *signed* — a short leg during
positive funding actually earns it — so this is an upper bound on the true cost.

Reproduce: `python3 run_tsmom_significance.py --dir data/cache --funding_bps 1.0`
(and `--funding_bps 0` for the gross baseline). lb=720, daily returns, 5.41y.

## Real funding levels (grounding the assumption)

Observed funding (OKX, 271 settlements ≈ 90 days, 2026), per 8h:

| | mean (signed) | abs mean | annualised (3×365, signed) |
|---|---:|---:|---:|
| BTC | +0.14 bp | 0.38 bp | +1.5% |
| ETH | +0.23 bp | 0.48 bp | +2.5% |
| SOL | -0.03 bp | 0.61 bp | -0.4% |

So the *signed* funding a long pays is ~0.1–0.2 bp/8h; a two-sided drag of
0.4 bp/8h already exceeds the observed signed mean, and the engine's default
1.0 bp/8h is a deliberate worst case.

## Significance vs funding drag — SOL lb=720 and the 3-major book

| funding bp/8h | SOL Sharpe | SOL HAC p | SOL P(SR≤0) | MAJORS Sharpe | MAJORS p | MAJORS P(SR≤0) |
|--------------:|-----------:|----------:|------------:|--------------:|---------:|---------------:|
| 0.0 (gross)   | +0.99 | **0.032** | 0.016 | +0.86 | 0.055 | 0.025 |
| 0.2           | +0.97 | **0.036** | 0.018 | +0.82 | 0.068 | 0.033 |
| 0.4           | +0.95 | **0.041** | 0.020 | +0.78 | 0.083 | 0.039 |
| 0.6           | +0.92 | **0.046** | 0.023 | +0.74 | 0.101 | 0.047 |
| 0.8           | +0.90 | 0.052 | 0.025 | +0.70 | 0.121 | 0.059 |
| 1.0 (worst)   | +0.88 | 0.059 | 0.028 | +0.66 | 0.145 | 0.068 |

(HAC two-sided p; **bold** = p < 0.05.)

## Findings

1. **Funding is material — the screen overstated the edge.** At the worst-case
   1.0 bp/8h two-sided drag, SOL's Sharpe falls 0.99 → 0.88 and it drops just
   below the bar (HAC p 0.032 → 0.059). A near-always-in book cannot ignore the
   holding cost, and the turnover-only screen did.

2. **But SOL lb=720 survives *realistic* funding.** Its HAC p stays < 0.05 up to
   ~0.6 bp/8h two-sided. Since the observed signed funding is only ~0.1–0.2 bp
   (and short legs *earn* positive funding rather than pay it), the realistic
   directional impact is milder than even the 0.4 bp two-sided figure — where SOL
   is still clearly significant (p=0.041, P(SR≤0)=0.020). **The break-even funding
   drag for SOL's edge is ~0.6–0.8 bp/8h two-sided, comfortably above reality.**

3. **The 3-major book is fragile to funding.** It is already boundary gross
   (p=0.055) and fails by 0.4 bp (p=0.083). Funding widens the gap between SOL
   (robust) and the diversified book (boundary) — reinforcing that the edge is
   concentrated in SOL, not in pooling.

## Verdict

**Funding is the single biggest cost the vectorised screen omitted, and it
matters — but SOL lb=720 TSMOM remains statistically significant at realistic
funding levels** (signed ~0.1–0.2 bp/8h; significant out to ~0.6 bp two-sided).
The honest caveat is now quantified rather than ignored: the edge has a
break-even funding rate of ~0.6–0.8 bp/8h, and a live deployment should monitor
realised funding against that bound. The 3-major book does not survive funding
cleanly and should be treated as boundary. This sharpens, and survives, the
"SOL lb=720 is the one genuine edge" conclusion.

_Funding modelled conservatively (two-sided drag, an upper bound); real funding
is signed and partly earned by short legs. Statistics seeded for reproducibility._
