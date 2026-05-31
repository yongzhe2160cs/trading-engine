# R1: TSMOM × Volatility-Regime Interaction — REFUTED

**Question.** Does the validated daily-rebalance TSMOM book (lookback=720,
vol_window=336, target_vol=0.20, max_lev=1.0, rebalance=24) earn its Sharpe
unevenly across volatility regimes? If so, conditioning position size on the
vol regime should add OOS alpha.

**Method.** Pooled BTC/ETH/SOL net-return bars split by the *realised vol known
at decision time* (the same annualised vol TSMOM uses for sizing, already
causal). Per-quartile Sharpe + Newey-West HAC t-stat. Then a tradable overlay:
de-risk to 0.5× in the top causal (expanding-window, no look-ahead) vol
quartile, compared IS vs OOS (last 6 months held out).

## Results

Sharpe is essentially flat across vol quartiles:

| quartile (ann vol) | n | mean bp/bar | Sharpe | HAC t | p |
|---|---|---|---|---|---|
| Q0 (0.15–0.49) | 34997 | 0.28 | 1.100 | 1.84 | 0.066 |
| Q1 (0.49–0.67) | 34996 | 0.29 | 1.194 | 2.14 | 0.032 |
| Q2 (0.67–0.89) | 34996 | 0.27 | 1.124 | 2.04 | 0.041 |
| Q3 (0.89–3.45) | 34996 | 0.22 | 0.946 | 1.71 | 0.088 |

Tradable de-risk-in-high-vol overlay:

| window | baseline Sharpe | overlay Sharpe | Δ |
|---|---|---|---|
| FULL | 1.360 | 1.373 | +0.013 |
| IS | 1.538 | 1.557 | +0.019 |
| **OOS** | **−0.333** | **−0.384** | **−0.051** |

OOS overlay-minus-baseline per-bar return: HAC t = −0.35, p = 0.73.

## Verdict: REFUTED

There is at most a faint Sharpe decline in the very top vol quartile (0.95 vs
~1.1–1.2), but it is not significant and **does not survive out-of-sample** —
the de-risk overlay helps marginally in-sample (+0.019) and *hurts* OOS
(−0.051, p=0.73). This is exactly what theory predicts: **inverse-volatility
position sizing already normalises returns across vol regimes by construction**,
so there is little residual interaction left to harvest. The negative OOS
baseline Sharpe (−0.33) reflects a weak last-6-months for trend, independent of
any vol conditioning.

No integration. The existing vol-targeting is the correct and sufficient
vol-regime treatment.
