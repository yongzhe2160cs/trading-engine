# Quant Deep-Dive — Deployed TSMOM Book (2026-05-31)

Pooled equal-weight BTC/ETH/SOL 1h TSMOM, validated config `lb=720 vw=336 tv=0.20 lev=1.0 reb=24`. Per-bar net returns (fees 5.5bp + slippage 5.0bp on turnover). Analyst: Session-12.

- **Sample:** 2021-01-01 → 2026-05-29  
- **Bars:** 47,382 hourly  (~5.41 years)  
- **Annualisation:** 8760 bars/yr

## 1. Sharpe decomposition — skill vs luck

| metric | value |
|---|---|
| Total return | 219.0% |
| CAGR | 23.92% |
| Annualised mean | 22.88% |
| Annualised vol | 16.96% |
| **Annualised Sharpe** | **1.349** |
| HAC mean t-stat (lags=15) | 3.152 |
| HAC two-sided p | 0.0016 |
| Bootstrap 95% CI | [0.514, 2.161] |
| Bootstrap P(SR≤0) | 0.0008 |
| Significant @5% | True |

**Read:** the 95% bootstrap floor is 0.514 Sharpe — i.e. even in the unlucky tail the edge stays positive. The lower CI retains ~38% of the point Sharpe, so the bulk of the 1.349 is skill, not a lucky draw (P(SR≤0)=0.0008).

## 2. Rolling 90-day annualised Sharpe — stability / decay

| metric | value |
|---|---|
| Rolling SR min / median / max | -5.141 / 1.388 / 6.260 |
| % of windows SR>0 | 80.7% |
| First-half Sharpe | 1.523 |
| Second-half Sharpe | 1.178 |
| Rolling-SR trend (per yr) | -0.270 (t=-15.727, p=0.0000) |

Quarter-mean rolling Sharpe:

```
2021-Q2  +3.24 | ########################################
2021-Q3  +2.47 | ########################################
2021-Q4  +2.15 | ########################################
2022-Q1  +1.64 | ##################################
2022-Q2  +0.62 | #####################
2022-Q3  +2.32 | ########################################
2022-Q4  -0.43 | #######
2023-Q1  +0.54 | ####################
2023-Q2  +1.00 | #########################
2023-Q3  +0.65 | #####################
2023-Q4  +3.61 | ########################################
2024-Q1  +2.30 | ########################################
2024-Q2  +1.66 | ##################################
2024-Q3  -0.42 | #######
2024-Q4  -0.21 | ##########
2025-Q1  +0.53 | ###################
2025-Q2  +2.04 | #######################################
2025-Q3  +2.31 | ########################################
2025-Q4  +1.45 | ###############################
2026-Q1  +0.63 | #####################
2026-Q2  -0.82 | ##
```

**Read:** the rolling-Sharpe linear trend is **downward** (-0.270 Sharpe/yr, t=-15.727). Treat the magnitude with care — 90-day windows overlap ~99%, so this is a heavily autocorrelated statistic (the HAC t corrects the SE but the point slope is leverage-sensitive to the rich 2021/2023 bull legs). The cleaner read is the **half-sample drop 1.523 → 1.178** plus the per-year table below: the edge is **regime-dependent, not monotonically dying** — strong in trending years (2021 2.37, 2023 2.19, 2025 1.53), weak in chop (2024 0.43) and negative 2026-YTD. Momentum needs trend; the recent softness is the price of admission, but 2026-YTD warrants live monitoring.

## 3. Drawdown depth & duration

| metric | value |
|---|---|
| Max drawdown | -18.2% |
| Time underwater | 96.8% of bars |
| # drawdown episodes | 420 |
| Median / 90pct episode depth | -0.3% / -2.0% |
| Median / max episode duration | 0d / 276d |
| Median / max recovery (closed) | 0d / 178d |
| Open (unrecovered) episodes | 1 |

Deepest 5 drawdowns:

| trough | depth | duration | recovered |
|---|---|---|---|
| 2024-10-10 | -18.2% | 276d | yes |
| 2023-01-10 | -14.2% | 208d | yes |
| 2022-04-20 | -13.6% | 138d | yes |
| 2026-04-30 | -11.6% | 94d | OPEN |
| 2024-02-13 | -10.9% | 63d | yes |

## 4. Return distribution & fat tails (per-bar)

| metric | value |
|---|---|
| Mean / std (bar) | 0.26bp / 18.1bp |
| Skewness | 0.550 |
| Excess kurtosis | 24.98 |
| Hit rate (bars>0) | 50.0% |
| Empirical 1% / 99% bar | -0.52% / 0.53% |
| 95% VaR Gaussian / Cornish-Fisher | 0.30% / 0.23% |
| 99% VaR Gaussian / Cornish-Fisher | 0.42% / 1.53% |

**Read:** the bar distribution is **fat-tailed** (excess kurtosis 24.98) and **right-skewed (momentum convexity)**. Cornish-Fisher 99% VaR is 1.53% vs Gaussian 0.42% — tail risk UNDERstated by a normal model.

## 5. Jensen's alpha vs BTC buy-and-hold

| metric | value |
|---|---|
| Beta to BTC | -0.001 (t=-0.710, p=0.4774) |
| Correlation to BTC | -0.005 |
| Annualised Jensen alpha | 22.93% |
| BTC buy-hold Sharpe (same window) | 0.587 |
| TSMOM Sharpe | 1.349 |

**Read:** the book carries beta -0.001 to BTC (corr -0.005) and a **22.9%/yr Jensen alpha**. Alpha is the dominant driver — this is genuine timing, not disguised beta.

## 6. Per-asset & per-year attribution

| asset | Sharpe | ann.mean | ann.vol | maxDD |
|---|---|---|---|---|
| BTC | 0.704 | 14.8% | 21.0% | -27.6% |
| ETH | 1.231 | 26.1% | 21.2% | -21.0% |
| SOL | 1.310 | 27.7% | 21.2% | -23.9% |

Per-calendar-year pooled Sharpe:

| year | Sharpe | return | bars |
|---|---|---|---|
| 2021 | 2.365 | 40.0% | 8747 |
| 2022 | 1.030 | 18.3% | 8760 |
| 2023 | 2.190 | 45.9% | 8759 |
| 2024 | 0.433 | 6.1% | 8784 |
| 2025 | 1.525 | 27.5% | 8760 |
| 2026 | -0.257 | -2.5% | 3572 |
