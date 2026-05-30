# Crypto-Specific Alpha Research — Five Hypotheses

Research into five crypto-market-structure / sentiment / calendar signals, held to
the same statistical discipline as the prior TSMOM and alt-data studies (Newey-West
HAC slope t-test, causal/leak-free features, OOS holdout, Bonferroni awareness).
**All data is free / keyless and reproducible from the downloaders in `data/`.**

## TL;DR verdict

| Hypothesis | Feed (keyless) | Full-sample HAC | OOS / robustness | Improves TSMOM? |
|---|---|---|---|---|
| **BTC Dominance → alts** | Coin Metrics `CapMrktCurUSD` | Marginal ETH chg 1d (p=0.044, t=+2.01) | Wrong sign; same-day t=−15.8 dominates | ❌ Refuted |
| **Fear & Greed (contrarian)** | Alternative.me daily index | SOL 7d t=4.30 p<0.0001 | OOS t=+0.91 p=0.36 (IS-dominated) | ❌ Refuted (Δsh +0.02, holdout SR −0.03) |
| **Google Trends** | pytrends monthly data | ETH z 7d t=2.55 (daily ffilled) | Monthly honest test: marginal/contradicted sign | ❌ Refuted (autocorrelation artifact) |
| **Exchange net-flow** | Coin Metrics community | BTC level 1d t=−2.05 p=0.040 | 1/8 tests at p=0.040; same finding as PR #6 | ❌ Refuted (chance within multiple testing) |
| **Weekend effect** | — | BTC/ETH/SOL diff p=0.33–0.71 | TSMOM book diff p=0.65 | ❌ No exploitable difference |

**Bottom line: none of the five signals survives to a deployable overlay. The TSMOM
baseline (lb=720, daily rebalance, 3 majors) remains the highest-confidence config.**

---

## 1. BTC Dominance (BTC.D)  ❌ Refuted

**Hypothesis**: when BTC.D rises sharply, altcoins (ETH/SOL) underperform. Signal
is constructed from the Coin Metrics community API (`CapMrktCurUSD`), summing a
20-coin basket to form the denominator (SOL and AVAX not in community tier; basket
self-adjusts). 2,706 daily rows, 2019-01-01 → 2026-05-29.

Downloader: `data/download_marketcap.py`  
Research: `analysis/crypto_alpha_research.py`

**Finding (next-day return, HAC slope, causal features):**

```
btc_dom→ETH  chg   1d   n=1974  t=+2.01  p=0.044  q_spread=+78.9b  sameday_t=−15.81  ** marginal
btc_dom→ETH  zchg  1d   n=1974  t=+1.89  p=0.058  (just below 5%)
btc_dom→SOL  all         p>0.27  (not significant)
```

**Why this is a false positive:**

1. **Wrong sign**: the slope is POSITIVE (+2.01), meaning rising BTC.D today predicts
   *positive* ETH return tomorrow — the opposite of the altcoin-rotation hypothesis.
   What is likely captured is a next-day *reversal* of the mechanical same-day
   BTC.D/ETH co-movement.

2. **Same-day tripwire fires**: same_day_t = −15.81 is enormous. A rise in BTC.D on
   day D mechanically coincides with a fall in ETH on day D (both priced off the same
   market-cap weights). The "predictive" slope at t+1 is a mean-reversion echo of this
   same-day shock, not an independent forward-looking signal.

3. **Fragile**: only `chg` at 1d horizon clears the 5% bar. The 7d horizon and all
   SOL features are far from significant. Not consistent across the feature family.

**Verdict: refuted.** The one marginal hit is a mechanical artifact, not alpha.

---

## 2. Fear & Greed Index  ❌ Refuted (IS-dominated)

**Hypothesis**: extreme fear is a contrarian buy signal (behavioural finance classic).
Alternative.me publishes a free daily 0–100 index (0 = Extreme Fear, 100 = Extreme
Greed) back to 2018-02-01. 3,037 daily rows.

Downloader: `data/download_feargreed.py`  
Research: `analysis/crypto_alpha_research.py`  
Overlay: `strategy/sentiment_overlay.py`, `run_sentiment_overlay_compare.py`

**Finding (next-day / 7-day return, HAC slope):**

```
fng→SOL  z      7d   n=1967  t=+4.30  p<0.0001  r²=5.4%   ** PREDICTIVE full-sample
fng→SOL  level  7d   n=1967  t=+4.16  p<0.0001  r²=5.2%   ** PREDICTIVE full-sample
fng→ETH  z      7d   n=1967  t=+2.28  p=0.023              ** PREDICTIVE full-sample
fng→BTC  all         p>0.17  (not significant)
```

**Sign reversal from the contrarian hypothesis**: the slope is *positive* (t=+4.30),
meaning high Fear & Greed predicts *positive* forward returns — greed → more greed →
higher prices. This refutes the contrarian story: F&G behaves as a trend-persistence
/ momentum-sentiment signal, consistent with the fact that TSMOM (sign of trailing
return) already captures much of this persistence.

**OOS holdout is decisive:**

```
SOL z 7d  IS (first 70%)  n=1376  t=+4.31  p<0.0001
SOL z 7d  OOS (last 30%)  n=591   t=+0.91  p=0.36    ← NOT predictive OOS
ETH z 7d  IS (first 70%)  n=1376  t=+1.60  p=0.11
ETH z 7d  OOS (last 30%)  n=591   t=+1.73  p=0.08    ← borderline, not significant
```

The full-sample t=4.30 is almost entirely an IS artifact. The OOS period (2024 onward)
carries no signal. This is consistent with regime change: F&G tracked crypto bull-market
momentum 2020–2023 but has no forward-looking content in the more mature, correlated
market structure of 2024–2026.

**TSMOM book overlay (n-boot=2000, 12-month holdout):**

```
mode    Sharpe  HAC p   boot CI            full ret   maxDD   hold ret   hold SR
none    +1.14   0.008   [+0.34, +1.91]     +163.3%    -19.0%  +6.1%      +0.44
tilt    +1.16   0.007   [+0.35, +1.95]     +215.2%    -20.7%  +6.3%      +0.41   (Δsh +0.02)
scale   +1.17   0.007   [+0.35, +1.96]     +216.5%    -20.7%  +6.4%      +0.41   (Δsh +0.02)
```

Δsh +0.02 is within noise. The 12-month holdout Sharpe *decreases* (+0.44 → +0.41)
with both modes — the opposite direction from improvement. Higher full-period return
comes with higher drawdown (lever-up effect), not edge improvement. **Not deployable.**

---

## 3. Google Trends  ❌ Refuted (autocorrelation artifact)

**Hypothesis**: search-volume momentum ("bitcoin", "ethereum", "crypto crash") predicts
price momentum — rising retail attention leads price.

Downloader: `data/download_gtrends.py` (pytrends, ~89 monthly rows 2019→2026).  
Research: `analysis/crypto_alpha_research.py`

**Important caveat — daily forward-fill is not daily data:**
Google Trends returns monthly granularity for multi-year windows. The downloader
forward-fills each monthly print to ~30 daily copies to align with the daily return
grid. This means the "daily" HAC t-tests see a regressor that is constant for ~30 days
in a row — a very slowly rotating series — but the HAC lag bandwidth (≈7 daily lags)
is far shorter than the 30-day autocorrelation block. The effective degrees of freedom
are vastly overstated, making daily t-statistics unreliable proxies for significance.

**Daily (inflated, unreliable):**
```
trend→ETH  zchg  7d  n=1947  t=+2.55  p=0.011  ** reported but inflated
trend→ETH  z     7d  n=1947  t=+2.06  p=0.039  ** same caveat
```

**Monthly honest cross-check (native frequency, proper HAC bandwidth):**
```
BTC  z     monthly  n=29  t=−2.05  p=0.040  (sign is NEGATIVE — contradicts daily)
ETH  z     monthly  n=29  t=−1.83  p=0.067  (not significant)
all other features: p>0.15
```

The monthly test uses the proper resolution and shows:
* Opposite sign on BTC versus the daily result — the daily result is an artifact.
* No significance on ETH at native monthly resolution (n=29 is also underpowered).
* BTC z monthly clears 5% but with only 29 obs and 4 features the Bonferroni-adjusted
  threshold is 0.0125 — it doesn't survive.

**Verdict: refuted.** The daily "hits" are autocorrelation artifacts from forward-filling
a monthly series. The monthly honest test shows no robust effect.

---

## 4. Exchange Net-flow (Coin Metrics community)  ❌ Refuted

**Hypothesis**: large exchange inflows signal sell pressure (coins moved to exchange
to sell). On-chain data with conservative 1-day look-ahead lag.

Downloader: `data/download_onchain.py` (from PR #6).  
Research: same HAC battery as in PR #6.

**Finding:**
```
netflow→BTC  level  1d  n=1973  t=−2.05  p=0.040   (correct sign, barely significant)
all other features: p>0.10
```

This is the **same marginal result found in PR #6**. Across the 8 features tested,
1 clears p=0.040. Applying a Bonferroni correction: 0.040 × 8 = 0.32, well above 0.05.
The same_day_t for the z feature is +2.98 (high), suggesting possible residual look-ahead
sensitivity; the raw level's same-day t=+1.60 is cleaner but still the pattern-of-one
concern remains.

**Verdict: refuted** (within-chance at multiple testing, consistent with PR #6 conclusion).

---

## 5. Weekend Effect  ❌ No exploitable difference

**Hypothesis**: crypto's 24/7 trading creates a calendar anomaly (weekend return premium
or discount), and TSMOM might perform better on weekdays.

**Finding (daily close-to-close HAC regression, UTC calendar):**
```
asset   wkday_bps  wkend_bps  diff_bps  diff_t  diff_p  wkday_SR  wkend_SR
BTC        +10.47      +6.17     -4.30   -0.37   0.710     +0.60     +0.57
ETH        +11.48     +18.60     +7.12   +0.42   0.675     +0.50     +1.11
SOL        +29.01     +53.79    +24.78   +0.97   0.334     +0.91     +2.04
```

No asset shows a statistically significant weekday/weekend difference (all p > 0.33).
While SOL weekends look higher in raw bps, the t=0.97 and wide interval make this
noise. SOL weekend Sharpe (+2.04) vs weekday (+0.91) is a sample artifact — SOL is
simply a high-vol, high-drift asset and the weekend sub-sample is small.

**TSMOM book weekday vs weekend:**
```
TSMOM (lb=720): weekday +6.75 bps (SR +1.34) vs weekend +5.07 bps (SR +1.46)
diff t=−0.46 p=0.65 — no significant difference
```

**Verdict: no exploitable calendar effect found.** TSMOM performs consistently across
the week; there is no Friday-to-Sunday shutdown or Monday-open effect to trade.

---

## Summary of new tooling

| File | Purpose |
|---|---|
| `data/download_marketcap.py` | Coin Metrics community `CapMrktCurUSD` → BTC dominance, 2019→ |
| `data/download_feargreed.py` | Alternative.me F&G index, daily 0–100, 2018→ |
| `data/download_gtrends.py` | pytrends monthly search-interest ("bitcoin", "ethereum", "crypto crash") |
| `analysis/crypto_alpha_research.py` | HAC battery + OOS holdout + monthly Trends cross-check + weekend effect |
| `strategy/sentiment_overlay.py` | F&G tilt/scale overlay on TSMOM (validated, gate-tested, off by default) |
| `run_sentiment_overlay_compare.py` | Full/holdout comparison runner |
| `tests/test_crypto_alpha.py` | 14 tests: causal features, overlay leak-freeness, loader round-trips |

The deploy gate (`analysis/tsmom_gate.py`) gained `--sentiment-overlay {none,tilt,scale}`
so F&G's effect on the PASS/FAIL verdict can be audited (gate still passes with all modes).

---

## Reproduce

```bash
# 1. Download (all free/keyless, into data/cache, gitignored)
python3 data/download_marketcap.py --start 2019-01-01
python3 data/download_feargreed.py
python3 data/download_gtrends.py --keywords bitcoin ethereum "crypto crash" --start 2019-01-01

# 2. Predictive-power research (HAC slope t-tests, OOS holdout, weekend effect)
python3 -m analysis.crypto_alpha_research --alt-assets ETH SOL

# 3. Sentiment overlay integration vs baseline TSMOM
python3 run_sentiment_overlay_compare.py

# 4. Deploy gate still passes (all signals neutral)
python3 -m analysis.tsmom_gate --sentiment-overlay tilt   # PASS
python3 -m analysis.tsmom_gate --sentiment-overlay scale  # PASS
```

## Standing conclusion

Five crypto-specific alpha hypotheses were tested with the project's standard
look-ahead-free HAC discipline. **All five are refuted as deployable signals:**

* BTC dominance: marginal same-day mechanical artifact, wrong sign.
* Fear & Greed: strong IS but zero OOS; sentiment overlay Sharpe-neutral/negative in holdout.
* Google Trends: daily t-stats are autocorrelation artifacts; monthly honest test: no signal.
* Exchange net-flow: same marginal one-of-eight hit as PR #6; within Bonferroni chance.
* Weekend effect: no significant calendar anomaly in raw returns or TSMOM book.

The TSMOM baseline (lb=720, daily rebalance, lev cap 1.0, 3 majors) remains the
highest-confidence deployable config. The F&G overlay is integrated, validated,
and gate-passing but remains **off by default** — the honest recommendation.
