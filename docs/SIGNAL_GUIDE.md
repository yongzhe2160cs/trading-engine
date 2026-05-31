# Signal Guide — Time-Series Momentum (TSMOM)

This guide explains the **TSMOM** signal that drives the deployable book: the math
behind it, what every output column means, how to read a live target, which knobs
exist, and how to interpret the numbers you'll see in the dashboard and the daemon
logs.

It is the companion to:

- `strategy/tsmom.py` — the implementation this guide documents line-for-line.
- [`STRATEGY.md`](../STRATEGY.md) — the research narrative and the path from the
  EMA-cross strategy to TSMOM.
- [`RISK_GUIDE.md`](RISK_GUIDE.md) — how a target *position weight* becomes a sized,
  risk-gated order.

> **One-sentence summary.** TSMOM goes long when the trailing N-bar return is
> positive and short when it's negative, and sizes each position so its *expected
> volatility* equals a fixed target — bigger positions in calm markets, smaller in
> wild ones — rebalancing once per day.

---

## 1. Why TSMOM (and not the EMA-cross strategy)

The repository began life as an EMA-crossover trend follower (`strategy/signals.py`).
Years of real-data validation (see [`STRATEGY.md`](../STRATEGY.md) and the memory
notes) reached an honest, negative conclusion: **the 1h EMA-cross strategy has no
statistically deployable edge on real BTC/ETH/SOL after costs.** It under-participates
(only ~16–60 trades per symbol over 5.4 years), so almost every symbol-year holds too
few trades to be significant.

TSMOM was the *concept change* that the research explicitly called for. It differs from
EMA-cross in three load-bearing ways:

| Property | EMA-cross | TSMOM |
| --- | --- | --- |
| Entry trigger | Moving-average crossover *event* | **Sign of the trailing return** (a state, evaluated every bar) |
| Market exposure | ~1–3 % of the time (event-driven) | **~always in** (continuous vol-targeted book) |
| Position size | Fixed fractional risk per trade | **Inverse-volatility** (vol-targeting) |
| Dominant cost | Trading fees (low turnover) | **Funding** (held through every 8h settlement) |
| Verdict on real data | Refuted | **SOL `lookback=720` is genuinely significant**, net of funding |

The deployable TSMOM config — `lookback=720`, `vol_window=336`, `target_vol=0.20`,
`max_leverage=1.0`, `rebalance=24` (daily), on the BTC/ETH/SOL book — is the **first
config in the project's history to clear the significance gate on the pooled book**
(`analysis/tsmom_gate.py`). See [`DEPLOYMENT_GUIDE.md`](DEPLOYMENT_GUIDE.md) for how to
re-run that gate yourself.

---

## 2. The core signal, step by step

At every bar `t`, TSMOM produces a signed **target position weight** — the fraction of
the leg's capital to hold, positive for long and negative for short. The computation
has three stages: **direction**, **size**, and **rebalance throttle**.

### 2.1 Direction — the sign of the trailing return

```
direction_t = sign( close_t / close_{t-lookback} - 1 )      ∈ {+1, 0, -1}
```

In words: *"Is the price higher than it was `lookback` bars ago? If so, go long. If
lower, go short."* On 1h candles the deployable `lookback=720` means **30 days** of
trailing return (720 / 24).

Internally this is computed in log space for numerical stability — see
`_trailing_momentum()`:

```python
log_close.shift(skip) - log_close.shift(skip + lookback)
```

With the baseline `skip=0` this is exactly `log(close_t) − log(close_{t-lookback})`,
whose **sign** is identical to `close_t / close_{t-lookback} − 1`. The function returns
the *strength* (the log return); callers take `np.sign(...)` to get the direction.

Three subtleties live here, all optional and all off by default so an unset
`TsmomParams` reproduces textbook Moskowitz-Ooi-Pedersen (2012):

- **`skip`** — measure momentum over the window *ending `skip` bars ago*, ignoring the
  most recent `skip` bars. This is the classic "12-1" construction that sidesteps
  short-term reversal. **Refuted for 1h crypto** (it was significantly *harmful* — 1h
  crypto is continuation, not reversal), so `skip=0`.
- **`decay_halflife`** — instead of an endpoint-to-endpoint return, use an
  exponentially-weighted mean of the per-bar returns (recent bars weighted more). As
  `halflife → ∞` the weights flatten and the sign converges to the plain endpoint
  return. Off by default.
- **`lookbacks`** (a tuple) — blend several horizons. See §2.5.

### 2.2 Size — inverse-volatility (vol-targeting)

A raw +1/−1 direction says nothing about *how much* to hold. TSMOM sizes each position
so its **expected annualised volatility equals `target_vol`** (default 20 %):

```
realised_vol_t  = annualised stdev of log returns over `vol_window` bars
weight_t        = clip( target_vol / realised_vol_t , 0 , max_leverage )
position_t      = direction_t * weight_t
```

The intuition: if an asset is realising 40 % vol and you want a 20 % position, you hold
`0.20 / 0.40 = 0.5×` notional. If it calms to 10 % vol, you hold `2.0×` — but the
**leverage cap** (`max_leverage`) stops it there.

`realised_vol()` annualises the rolling log-return standard deviation by
`√(bars_per_year)`, with `bars_per_year = 24 × 365 = 8760` for 1h candles:

```python
log_ret = np.log(close / close.shift(1))
log_ret.rolling(window).std(ddof=0) * np.sqrt(bars_per_year)
```

**Why vol-targeting matters more than direction.** On the deployable config the leverage
cap *barely binds* — crypto realises far more than 20 % vol, so average exposure is only
~0.32×. That means the book naturally runs well under its cap, which is why
`max_leverage=1.0` and `max_leverage=2.0` produce near-identical Sharpe (1.14 vs 1.15)
and **identical −19 % max drawdown** (drawdown is a property of the *signal*, not the
leverage). Deploy at the lower cap for zero liquidation risk.

### 2.3 The rebalance throttle — the breakthrough

Naively, you'd recompute `position_t` every bar. But re-targeting the vol position every
hour churns the book on vol *noise*: ~66× turnover per year, where turnover cost is ~4×
the funding cost. The fix (`rebalance` parameter) updates the position only on every
`rebalance`-th bar and **forward-fills (holds) it in between**:

```python
if p.rebalance > 1:
    grid = (np.arange(len(position)) % p.rebalance) == 0
    position = position.where(grid).ffill().fillna(0.0)
```

Setting `rebalance=24` (rebalance **daily** on 1h candles) roughly **doubled net Sharpe**
(SOL +0.88 → +1.21; the 3-major book +0.66 → +1.15) and flipped the verdict from
"borderline" to **significant net of funding**. It is also the only economically-sane
live choice — no real desk re-trades a position every hour. The forward-fill uses only
past rebalance bars, so it stays causal/leak-free.

Robustness was checked: **21 of 24** daily rebalance-hour offsets are HAC-significant for
both SOL and the book, so the daily cadence is not a magic-hour artifact.

### 2.4 The four output columns

`tsmom_signals(df, params)` returns a DataFrame aligned to `df.index`:

| Column | Range | Meaning |
| --- | --- | --- |
| `direction` | `[-1, +1]` | Signed momentum signal. With one lookback it is exactly `+1/0/-1`. With a blend, the **mean sign** across horizons (a conviction score). |
| `vol` | `≥ 0` | Annualised realised volatility estimate used for sizing. |
| `weight` | `[0, max_leverage]` | Vol-targeted, leverage-capped sizing factor (unsigned). |
| `position` | `[-max_leverage, +max_leverage]` | `direction × weight` — **the signed target exposure** (fraction of the leg's equity). This is the column everything downstream consumes. |

### 2.5 Multi-horizon blends (optional)

If you set `lookbacks=(168, 360, 720)` instead of a single `lookback`, `direction`
becomes the **average of each horizon's sign**:

```python
direction = sum(np.sign(...) for lb in horizons) / len(horizons)
```

So "2 of 3 horizons long" gives `direction = +1/3` — a conviction score that scales the
position down when horizons disagree. Blending is the standard MOP-2012 robustness device
that removes the single-lookback choice as an overfit lever. **In this repo it is an
available option, not the default** — blending *diluted* the SOL/ETH winners on our
universe (the edge is concentrated in long lookbacks ~600–840 bars / 25–35 days, and
short horizons fail), so the deployable config uses a single `lookback=720`.

---

## 3. Causality — why this is leak-free

Every TSMOM term uses only data available at decision time. This is not incidental; it's
enforced and tested.

- **Direction** at bar `t` uses `close_t` and earlier (the trailing return *ends* at the
  current close).
- **Vol** at bar `t` uses the rolling window of returns up to `t`.
- **The position decided at the close of bar `t` is applied to the return realised from
  `t → t+1`** (`fwd_ret = close.shift(-1) / close - 1.0`). You never earn the return of
  the bar you used to *form* the signal.
- **Warmup** forces the first `warmup` bars flat, where
  `warmup = max(lookback + skip, vol_window + ...)`. Everything before the longest
  window is partial/undefined and emitted as `0.0`.

A truncated-run property test (closed positions in a partial run are identical to those
in the full run) guards against look-ahead regressions.

---

## 4. Reading a live target

`latest_target_position(df, params)` is the operational decision for **one asset**. It
runs `tsmom_signals` and returns the last bar — which, because of the rebalance
forward-fill, *is* the correctly-held position (on a non-rebalance bar it returns the
position carried from the last rebalance bar):

```python
from strategy.tsmom import TsmomParams, latest_target_position
from config.settings import TSMOM_DEPLOY_PARAMS

params = TsmomParams(**TSMOM_DEPLOY_PARAMS)
target = latest_target_position(sol_ohlcv_df, params)
# {
#   'direction': +1.0,        # long
#   'weight':     0.45,       # vol-target sizing factor (45% notional)
#   'position':  +0.45,       # signed target exposure  = direction × weight
#   'vol':        0.44,       # SOL realising ~44% annualised vol right now
#   'asof':       Timestamp('2026-05-30 00:00:00+00:00'),
# }
```

For the **whole book**, `latest_target_positions(data, params)` maps each symbol to its
target dict. Equal-capital sizing means each leg's notional is
`(equity / n_assets) × position`; the caller (the daemon) applies the capital split and
converts the weight to contracts. The convenient CLI wrapper is:

```bash
python run_tsmom_signal.py        # prints today's target per leg for your equity
```

### How to read the numbers

- `position = +0.45` → **go 45 % long** this leg's allocated capital.
- `position = -0.30` → **go 30 % short**.
- `position = 0.0` → **flat** (either momentum is exactly zero, or you're inside warmup).
- `direction` tells you *which way*; `weight` tells you *how convinced the vol-target is*.
- A **rising `vol`** with unchanged `direction` will *shrink* `position` at the next
  rebalance — the book de-risks automatically as the asset gets choppier.

A live loop can call `latest_target_position` every hour cheaply and only send orders
when the target actually moves (i.e. on rebalance days), since the held position is
forward-filled on all other bars.

---

## 5. Costs the signal must clear

The vectorised backtest (`backtest_tsmom`) and the per-bar return series
(`tsmom_net_returns`) charge two kinds of cost. **Both matter, but funding is the one
naïve screens miss.**

### 5.1 Transaction cost (on turnover)

```python
cost_rate = (fee_bps + slippage_bps) / 10_000
turnover  = pos.diff().abs().fillna(pos.abs())   # |Δposition|; first bar = open cost
transaction_cost = turnover * cost_rate
```

Defaults: `fee_bps=5.5` (Bybit taker), `slippage_bps=5.0`. Daily rebalancing keeps
turnover low, which is the whole point of §2.3.

### 5.2 Funding (on held notional)

A near-always-in book pays funding on its *held* notional every 8h settlement
(00:00/08:00/16:00 UTC), regardless of turnover:

```python
funding = funding_drag(df.index, pos, funding_bps)
# = |position| × (funding_bps / 10_000)  at each settlement bar, else 0
```

`funding_drag()` is modelled as a **two-sided drag** on `|position|` — i.e. an *upper
bound* on the true cost, because we lack multi-year real funding history and a short leg
during positive funding would actually *earn* it. This conservatism is deliberate: the
edge has to survive the worst case.

**Funding sensitivity (the key result):** SOL `lb=720` stays HAC-significant up to
~0.6 bp/8h two-sided funding (`p=0.041` at 0.4 bp). Observed *real* funding is only
+0.14 / +0.23 / −0.03 bp/8h (signed, BTC/ETH/SOL over 271 OKX settlements) — so **SOL
survives realistic funding**, breaking only near the worst-case 1.0 bp (`p=0.059`). The
3-major book is more fragile (fails by 0.4 bp), which is why the *edge is concentrated in
SOL*, not in the pooling.

The live system continuously tracks **realised** funding against a ~0.7 bp/8h break-even
accrual (`FUNDING_BREAKEVEN_BPS`) and alerts when cumulative funding overshoots it — see
[`RISK_GUIDE.md`](RISK_GUIDE.md) §funding and `live/metrics.py`.

---

## 6. The portfolio book

`backtest_tsmom_portfolio(data, params)` builds the **equal-capital** 3-major book:

1. Compute each leg's per-bar net return (`tsmom_net_returns`).
2. Align all legs on their common (intersection) index, so every bar averages the same
   set of assets (a leg never silently drops in/out).
3. `port = frame.mean(axis=1)` — equal-capital split = simple mean of per-asset returns.

Because each leg already targets the *same* vol, equal-weighting `N` imperfectly
correlated legs cuts portfolio vol toward `target / √N_eff`. That diversification is what
lifts the **t-statistic** above any single name — the metric the gate cares about. The
result dict reports `avg_pairwise_corr` as the diversification read.

> **Widening the universe is refuted.** Adding 8 more liquid perps
> (BNB/XRP/ADA/DOGE/LTC/LINK/DOT/AVAX) *lowered* the book t-stat (11-asset `t=0.54` vs
> 3-major `t=2.19`). Crypto momentum is asset-heterogeneous: SOL/ETH/AVAX carry it, LTC
> is anti-momentum (`t=-2.74`), others are negative. Even a leak-free walk-forward filter
> only reaches `t=0.93`. More assets ≠ more edge on this universe.

---

## 7. Interpreting the backtest metrics

`backtest_tsmom` returns:

| Metric | How it's computed | How to read it |
| --- | --- | --- |
| `total_return` | `equity[-1]/equity[0] − 1` | Cumulative net return over the sample. |
| `cagr` | annualised from `total_return` and years-in-market | Compound growth rate. |
| `sharpe` | `mean/std × √bars_per_year`, over **active bars only** | Risk-adjusted return. **This is the headline metric.** |
| `sortino` | like Sharpe but downside-deviation denominator | Penalises only downside vol. |
| `max_drawdown` | min of `(equity − running_max)/running_max` | Worst peak-to-trough. ~−19 % on the deployable config — and **leverage-invariant**. |
| `calmar` | `cagr / |max_drawdown|` | Return per unit of worst drawdown. |
| `exposure` | `bars_in_market / total_bars` | Fraction of time holding a non-flat position. |
| `avg_turnover` | mean `|Δposition|` per bar | Trading intensity; daily rebalance keeps this low. |
| `total_funding_drag` | `Σ funding` | Total funding paid — watch this vs `total_cost_drag`. |

**Use `sharpe` net of funding as the headline.** The per-trade-style metrics overstate at
low exposure; this implementation already computes Sharpe over active bars and annualises
correctly. The two significance frameworks in `analysis/significance.py` (Newey-West HAC
t-stat; Politis-Romano stationary-bootstrap Sharpe CI) are the *statistical* read on top
of the point estimate — a high Sharpe with `p > 0.05` is not deployable.

---

## 8. Parameter reference (`TsmomParams`)

| Param | Default | Deployable | Meaning |
| --- | --- | --- | --- |
| `lookback` | 168 (7d) | **720 (30d)** | Trailing-return window in bars. The edge lives in long lookbacks (plateau ~600–840). |
| `lookbacks` | `None` | `None` | Tuple of horizons to blend (overrides `lookback`). Dilutes winners here. |
| `vol_window` | 168 | **336 (14d)** | Realised-vol estimation window. |
| `target_vol` | 0.20 | **0.20** | Annualised vol target per position. |
| `max_leverage` | 2.0 | **1.0** | Cap on `|weight|`. Barely binds; deploy at 1.0 for zero liquidation risk. |
| `rebalance` | 1 | **24 (daily)** | Bars between position updates. The breakthrough knob. |
| `bars_per_year` | 8760 | 8760 | For annualising vol (1h → 24×365). |
| `min_periods` | `None` | `None` | Override warmup (default = longest window). |
| `skip` | 0 | 0 | Skip recent bars (12-1 style). **Refuted** for 1h crypto. |
| `decay_halflife` | `None` | `None` | Exp-weight per-bar returns instead of endpoint return. Off. |
| `vol_scales` | `None` | `None` | Multi-scale vol sampling steps, e.g. `(1,4,24)`. Off. |

The deployable values live in **one place** — `config/settings.TSMOM_DEPLOY_PARAMS` —
which `run_monthly_reopt.py` rewrites monthly when a new config clears OOS Sharpe > 0.5
*and* the deploy gate. Every consumer (`analysis.tsmom_gate`, the daemon, the dashboard)
builds its `TsmomParams` from that dict, so there is a single source of truth for what the
engine deploys.

---

## 9. Worked example

```python
import pandas as pd
from strategy.tsmom import TsmomParams, tsmom_signals, backtest_tsmom
from config.settings import TSMOM_DEPLOY_PARAMS

# 1. Load 1h OHLCV with a UTC DatetimeIndex and a `close` column.
df = pd.read_csv("data/cache/SOL_USDT_USDT_1h.csv", parse_dates=["timestamp"],
                 index_col="timestamp")

params = TsmomParams(**TSMOM_DEPLOY_PARAMS)   # lb=720, vw=336, tv=0.20, lev=1.0, reb=24

# 2. Inspect the signal columns.
sig = tsmom_signals(df, params)
print(sig.tail()[["direction", "vol", "weight", "position"]])

# 3. Backtest it net of conservative funding.
m = backtest_tsmom(df, params, fee_bps=5.5, slippage_bps=5.0, funding_bps=1.0)
print(f"Sharpe {m['sharpe']:.2f}  CAGR {m['cagr']:.1%}  maxDD {m['max_drawdown']:.1%}  "
      f"exposure {m['exposure']:.0%}  funding drag {m['total_funding_drag']:.4f}")
```

---

## 10. Common questions about the signal

**Q: Why is the position usually well under the leverage cap?**
Crypto realises 40–80 % vol; the vol-target wants `0.20 / vol < 0.5×` most of the time, so
the cap rarely binds. Average exposure is ~0.32×.

**Q: The signal flipped direction but my live position didn't change. Bug?**
Probably not. On non-rebalance bars the position is forward-filled. It only changes on the
daily rebalance bar. Check `asof` against the rebalance hour.

**Q: Can I run TSMOM on a different timeframe?**
Yes, but set `bars_per_year` accordingly (e.g. `24*365` for 1h, `365` for daily) so vol
annualisation is correct, and re-derive `lookback`/`vol_window`/`rebalance` in the new
bar units. Note: higher timeframes *collapse* trade counts on this universe (see
[`MULTI_TF_TSMOM_FINDINGS.md`](../MULTI_TF_TSMOM_FINDINGS.md)).

**Q: Is short exposure worth it?**
Yes for TSMOM (unlike EMA-cross). TSMOM shorts *contribute*: long-short `t=2.19` >
long-only `t=1.61` — the 2022 bear-market shorts add edge.

**Q: Where does the −19 % drawdown come from, and can I reduce it with less leverage?**
It's a property of the *signal path*, not the leverage — it's invariant to
`max_leverage`. To change it you'd have to change the signal (lookback, rebalance, or the
universe), not the sizing cap.

---

*See also:* [`STRATEGY.md`](../STRATEGY.md), [`RISK_GUIDE.md`](RISK_GUIDE.md),
[`DEPLOYMENT_GUIDE.md`](DEPLOYMENT_GUIDE.md), and `analysis/tsmom_gate.py`.
