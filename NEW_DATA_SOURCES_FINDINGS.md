# New Data Sources — Alpha Beyond 1h OHLCV

Research into three alternative data sources to find genuine predictive signal
beyond price bars, held to the same statistical discipline as the TSMOM
validation (Newey-West HAC, stationary bootstrap, out-of-sample holdout, leak-free
construction). **All data is free / keyless and reproducible from the downloaders
in `data/`.**

## TL;DR verdict

| Source | Free/keyless feed | Predictive (HAC p<0.05)? | Improves TSMOM book? |
|---|---|---|---|
| **Implied vol (DVOL)** | Deribit `get_volatility_index_data` | **YES** on BTC (t≈2.5–2.9), borderline ETH (t=1.84) | **No** — Sharpe-neutral (±0.04) |
| **Funding (sentiment)** | Binance Vision monthly dumps (2020→) | **No** — all p>0.5 both assets | n/a (refuted) |
| **On-chain (MVRV, netflow)** | Coin Metrics community API | **No** after look-ahead fix | n/a (refuted) |

**One signal is genuinely real (BTC implied vol), but its economic magnitude
(r²<1%) is too small to lift a portfolio book that already vol-targets on the
closely-correlated *realised* vol. The TSMOM deploy gate PASSES with or without
the overlay; the honest recommendation is to ship the baseline and keep the
validated overlay available but off.**

---

## 1. Implied volatility — Deribit DVOL  ✅ real but small

DVOL is Deribit's 30-day forward-looking implied-vol index (the crypto VIX),
derived from the full options surface — genuinely *different* information from
price bars (forward-looking, options-market positioning). Downloader:
`data/download_dvol.py` (BTC + ETH, hourly, 2021-04 → present, 45k candles each;
SOL has no DVOL index). Research: `analysis/signal_research.py`.

**Finding (next-day return, HAC slope t-test, `analysis/signal_research.py`):**

```
### BTC
dvol  chg   n=1883  t=+2.93  p=0.003  q_spread=+65 bps   ** PREDICTIVE
dvol  z     n=1825  t=+2.46  p=0.014  q_spread=+71 bps   ** PREDICTIVE
dvol  zchg  n=1824  t=+2.29  p=0.022  q_spread=+37 bps   ** PREDICTIVE
### ETH
dvol  z     n=1825  t=+1.84  p=0.066                      (same sign, weaker)
```

A rise/high level in implied vol predicts a **positive** next-day return — the
crypto analog of the well-documented VIX-spike → next-day rebound effect (fear is
mean-reverting). The signal is **consistent across three feature encodings on BTC**
and **directionally identical on ETH** (just below 5%), which argues for a real
effect rather than a single-spec fluke. Economic size is small: r² < 1%,
quintile spread ~65 bps/day.

**Vol-of-vol (VVIX analog):** the `dvol vov` feature (z-scored rolling std of DVOL
changes) carries **no** marginal predictive power (t≈0.03 both assets). The level
and change of IV matter; its second moment does not.

### Integration into TSMOM (`strategy/iv_overlay.py`, `run_iv_overlay_compare.py`)

Two leak-free overlays on the deployable book (lb=720, daily rebalance, lev cap
1.0, 3 majors); DVOL covers BTC & ETH legs only (SOL passes through):

* **derisk** — volatility-managed exposure (Moreira-Muir 2017): scale down when
  implied vol is in a high regime, up when calm.
* **tilt** — the empirical fear→bounce long bias.

```
mode     Sharpe  HAC p     boot CI        full ret  maxDD    12mo holdout   hold Sharpe
none     +1.14   0.008   [+0.35,+1.92]    +163.3%  -19.0%      +6.1%          +0.44
derisk   +1.12   0.012   [+0.31,+1.91]    +208.6%  -22.4%      +7.2%          +0.45
tilt     +1.10   0.010   [+0.33,+1.86]    +156.3%  -18.7%      +8.0%          +0.55
```

* **Risk-adjusted improvement is ~zero** (ΔSharpe −0.02 / −0.04), robust across a
  derisk-strength sweep (0.25→1.0: ΔSharpe −0.01 to −0.03) and on the DVOL-native
  **BTC+ETH-only** book (ΔSharpe +0.01 / −0.04). Not knife-edge — robustly neutral.
* `derisk` *reshapes* the profile (lever-up-in-calm → more return AND more
  drawdown, proportionally) but adds no Sharpe.
* `tilt` improves the 12-month holdout Sharpe (+0.44→+0.55) but nudges full-period
  Sharpe down — a single window, not enough to claim robust improvement.
* **The deploy gate PASSES under all three** (`python3 -m analysis.tsmom_gate
  --iv-overlay {none,derisk,tilt}`): HAC p stays <0.05, SOL fold t=2.18 unchanged.

**Why it doesn't add Sharpe:** (i) DVOL only covers 2 of 3 legs and SOL is the
dominant edge — diluted; (ii) r²<1% is real but economically small; (iii) TSMOM
already vol-targets on *realised* vol, which is highly correlated with implied
vol, so the incremental information is thin.

## 2. Funding rate as a sentiment signal  ❌ refuted

Hypothesis: persistently positive funding = crowded long = mean-reversion risk.
Downloader `data/download_funding_history.py` solved the history problem — OKX
only retains ~3 months, but **Binance Vision publishes keyless monthly funding
dumps back to 2020** (BTC/ETH/SOL, 6,936 settlements each, signed rates).

**Finding:** funding (level, z-score, change, vol) has **no** predictive power for
next-day returns on either asset — every feature p>0.5 (BTC `funding z` t=0.61
p=0.54; ETH all |t|<1.3). The "crowded-long → reversion" story does not survive at
the daily horizon. This is consistent with the earlier funding-*arb* refutation:
funding is a cost to model, not an alpha source. (The signed multi-year series is
still independently useful for realistic funding-cost modelling in the gate.)

## 3. On-chain (MVRV, exchange netflow, active addresses)  ❌ refuted

Glassnode's free tier requires an account API key (keyless endpoint → 401), so it
is **not** usable under the "no paid keys" constraint. **Coin Metrics' community
API is genuinely keyless** and exposes a subset of the same fundamentals;
downloader `data/download_onchain.py` (BTC/ETH daily, 2021→, 1,975 rows each).
Available community-tier metrics: **MVRV** (`CapMVRVCur`), **exchange flows**
(`FlowInExNtv`/`FlowOutExNtv` → net flow), active addresses, tx count. *(SOPR,
NVT, realised cap, fees are gated to paid tiers — out of scope.)*

**A look-ahead correction was decisive.** A daily on-chain metric for UTC-day D is
only finalised at ~(D+1) 00:00 — *after* the end-of-day decision point. Before
fixing this, exchange net-flow looked strongly predictive **with the wrong
economic sign** (inflow → +return, t=+2.98). Lagging the on-chain series one day
(`shift(1)`, conservative) **flipped net-flow to the correct sign and killed 3 of
its 4 significant features** — a textbook look-ahead artifact, caught.

**Finding (after the lag fix):** net exchange flow's raw *level* barely clears on
BTC (t=−2.05, p=0.040, correct sign: inflow → next-day sell pressure) but the
feature family is inconsistent and nothing clears on ETH; MVRV shows no daily
predictive power on either asset (it is a multi-month valuation oscillator, not a
daily-return predictor). Against 40 tests, one p=0.040 is within chance. **Not
robust enough to deploy.**

---

## Reproduce

```bash
# 1. Download the new data (all free/keyless, into data/cache, gitignored)
python3 data/download_dvol.py            --currencies BTC ETH
python3 data/download_funding_history.py --symbols BTC ETH SOL
python3 data/download_onchain.py         --assets btc eth

# 2. Predictive-power research (HAC slope t-tests)
python3 -m analysis.signal_research --assets BTC ETH

# 3. Integrate DVOL into TSMOM and compare (full + holdout)
python3 run_iv_overlay_compare.py

# 4. Rerun the deploy gate with the signal folded in
python3 -m analysis.tsmom_gate --iv-overlay derisk   # PASS (neutral)
```

## Standing conclusion

The richer-data frontier yields **one genuine but economically small signal (BTC
implied vol)** and **two refutations (funding-as-sentiment, on-chain)** — the
latter only honest after removing an on-chain look-ahead that had manufactured a
wrong-signed "alpha". DVOL is integrated, validated, and gated, but the deployable
TSMOM book is **not improved** by it on a risk-adjusted basis. Ship baseline; the
overlay is available, leak-tested, and gate-passing if a future, DVOL-native
universe (BTC/ETH options book) makes it worth the complexity.
