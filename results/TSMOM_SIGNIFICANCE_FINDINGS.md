# TSMOM Return-Level Significance — the higher-power read

The TSMOM verdict ("real but borderline") rested on the **across-fold Sharpe
t-ratio** (`run_tsmom_validate.py`, n = 6–12 folds). That test is deliberately
conservative and **low-power**: it reduces 5+ years of data to a dozen numbers
and is dominated by fold-to-fold Sharpe variance (the 2022 bear fold alone can
sink it). A strategy with a genuinely significant return series can fail it.

This is the complementary, **higher-power** test the momentum literature uses:
judge the strategy's **daily return series** directly.

- **Newey-West (HAC) t-stat on the mean daily return** — corrects the standard
  error for the autocorrelation that held positions induce (7 lags auto-selected
  here), so significance is neither over- nor under-stated.
- **Annualised Sharpe** with the identity `t_mean = Sharpe * sqrt(years)` (the
  HAC t is its autocorrelation-robust version).
- **Stationary-bootstrap 95% Sharpe CI** (Politis-Romano, block resampling that
  preserves serial dependence) + bootstrap `P(Sharpe <= 0)`.

PASS = HAC two-sided p < 0.05 **and** the bootstrap 95% Sharpe CI excludes 0.

Reproduce: `python3 run_tsmom_significance.py --dir data/cache --n-boot 5000`
(daily returns, 1975 obs / 5.41y, costs 5.5 bps fee + 5.0 bps slippage,
bootstrap seed 0 → numbers reproducible).

## Results — config lb=720 vw=336 (the deployable long lookback)

| series | Sharpe | NW t | HAC p | boot 95% CI | P(SR<=0) | verdict |
|--------|-------:|-----:|------:|:-----------:|---------:|:-------:|
| BTC | +0.34 | +0.76 | 0.446 | [-0.55, +1.19] | 0.234 | not sig |
| ETH | +0.72 | +1.58 | 0.115 | [-0.15, +1.59] | 0.054 | not sig |
| **SOL** | **+0.99** | **+2.14** | **0.032** | **[+0.09, +1.84]** | **0.016** | **SIGNIFICANT** |
| MAJORS (eq wt) | +0.86 | +1.92 | 0.055 | [-0.02, +1.68] | 0.028 | borderline |

At lb=336 nothing is significant (BTC turns negative; ETH/SOL t ≈ 1.1–1.2) —
consistent with the standing finding that only the **long** lookbacks survive
costs.

## Findings

1. **SOL lb=720 is genuinely significant** on the powerful test — HAC p=0.032
   *and* the bootstrap Sharpe CI [+0.09, +1.84] excludes zero (P(SR<=0)=1.6%).
   This is the **same single config** that uniquely cleared the fold-based bar at
   both 6 and 12 folds (`TSMOM_VALIDATION.md`). Two independent significance
   frameworks now agree on it — the strongest evidence in the project.

2. **The 3-major book is marginally significant — right on the line.** The
   bootstrap one-sided read is significant (P(SR<=0)=2.8%) but the symmetric 95%
   CI dips a hair below zero (-0.02) and the two-sided HAC p is 0.055. Honest
   call: **on the boundary**, not a clean pass. Diversifying the three majors
   does not lift it above the strongest single leg (SOL) — same lesson as the
   universe study: crypto momentum is concentrated, not additive.

3. **The two test families are consistent, not contradictory.** Everything that
   passes here is long-lookback and SOL-led; everything the fold test flagged as
   variance-driven (ETH fold-count-sensitive, BTC never passing) shows the same
   ordering here. The "borderline" label was *partly* the low power of the fold
   test — the return-level test promotes SOL lb=720 to a clean pass — but it is
   *also* a real ceiling: even 5.4 years of daily data cannot push BTC or the
   pooled book over the bar.

## Verdict

**SOL lb=720 TSMOM is the one config that clears both the conservative fold bar
and the powerful return-level bar — a genuine, statistically significant edge.**
The ETH and 3-major books are real-but-boundary. This refines, but does not
overturn, the standing "real but borderline" stance: there *is* a clean signal
inside TSMOM, and it is SOL at the long lookback. Deploy stance: SOL lb=720 is
the defensible single-name candidate (small size, keep validating); the majors
book is a boundary diversifier, not a free significance upgrade.

_All statistics emitted in-process from the backtest; bootstrap seeded for
reproducibility._
