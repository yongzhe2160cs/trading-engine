# Crypto Trading Engine

Automated trend-following trading system for crypto perpetual futures.
Exchange: **Bybit** (USDT-margined linear perps, free testnet).
Strategy: **EMA crossover + multi-filter entry + ATR risk sizing + trailing/partial-TP exits**, with a backtester that models **realistic costs** (fees, funding) and honest drawdown.

---

## Quick Start

```bash
pip install -r requirements.txt
cp .env.example .env   # fill in Bybit API keys (only needed for live/real-data fetch)
```

### Backtest on synthetic data (no API keys)
```bash
python run_backtest.py --no-wfo --days 365          # via the live fetcher path
python -m analysis.benchmark --seeds 10 --generator realistic   # multi-seed harness
```

### Backtest on real data (CSV/Parquet, no ccxt needed)
```bash
# Download 5.4y of real BTC/ETH/SOL 1h (keyless public mirror, no API key):
python -m data.download_binance --symbols BTCUSDT ETHUSDT SOLUSDT --start 2021-01-01
# Then backtest / diagnose:
python run_backtest_csv.py --dir data/cache --symbols BTC/USDT:USDT ETH/USDT:USDT SOL/USDT:USDT
python run_real_compare.py --dir data/cache          # chronological IS/OOS across configs
python -m analysis.signal_funnel data/cache/BTC_USDT_USDT_1h.csv   # why so few trades?
python -m analysis.regime_breakdown --dir data/cache              # per-year vs buy&hold
```
CSV columns are auto-detected (timestamp aliases, epoch ms/s or ISO, OHLCV casing).
`--mc N` adds a Monte-Carlo bootstrap; multiple symbols print a portfolio summary.

#### What real data actually says (5.4y BTC/ETH/SOL 1h, net of costs) — read this
- **The edge is thin and regime-dependent.** Full-period portfolio (long-only default): **+1.0% / sharpe_daily +0.11**. Switching long-only→long+short *worsens* it to −2.15% / −0.21 (shorts are net-negative on BTC and SOL).
- **The strategy massively under-participates.** It only enters on a fresh EMA crossover (~16–60 trades/symbol over 5.4y, ~1% time in market). In 2021 SOL rose +10,908% and the strategy captured ~0.3% of it; in 2023 BTC rose +156% and the strategy *lost* money. Most symbol-year buckets have <10 trades — no statistical significance.
- **Over-participating does not fix it.** `entry_mode="state"` (hold the trend, not just the crossover) raised exposure but *hurt* risk-adjusted returns everywhere — mid-trend entries buy worse prices and get chopped. Kept as a measured-worse option; default is `"cross"`.
- **Selectivity generalises.** ADX-on configs do better out-of-sample than loose ones, which overfit in-sample and die OOS. **Do not config-fish on these tiny per-symbol samples.**

### Research-backed strategies (added after the EMA audit)

Several strategies were implemented test-first and screened on the same real
data. Each has its own module, runner, and findings write-up in `results/`.
Verdicts at a glance (all net of realistic costs + funding):

| Strategy | Module | Verdict |
|----------|--------|---------|
| **Time-Series Momentum (TSMOM)** | `strategy/tsmom.py` | ✅ **Survivor** — significant on the 3-major book (HAC p=0.008), daily rebalance, −19% DD |
| Cross-Sectional Momentum (XSMOM) | `strategy/xsmom.py` | ❌ Refuted — dollar-neutral insignificant (p=0.17); long-only is just beta, −86% DD |
| Funding-rate arb | `strategy/funding_arb.py` | ❌ Refuted — mean funding ≪ round-trip cost |
| BTC-ETH Kalman stat-arb | `strategy/stat_arb.py` | ❌ Refuted — doesn't revert fast enough at 1h |
| EMA crossover (original) | `strategy/signals.py` | ❌ ~Zero edge — under-participates, fails `edge_gate` |

- **Time-Series Momentum — TSMOM (`strategy/tsmom.py`).** Direction = sign of the
  trailing N-bar return; position vol-targeted (Moskowitz-Ooi-Pedersen 2012).
  **The one survivor — and, with realistic *daily* rebalancing, a genuinely
  significant edge on the whole 3-major (BTC/ETH/SOL) book, net of conservative
  funding.** The story arc, each step a separate findings doc:
  - A single 70/30 split first flagged an ETH edge (`TSMOM_FINDINGS.md`);
    rigorous multi-fold validation downgraded it to *borderline* and isolated
    **SOL lb=720** as the only config clearing the |t|>=2 fold bar at 6 *and* 12
    folds (`TSMOM_VALIDATION.md`).
  - A higher-power **return-level test** — Newey-West HAC t-stat +
    stationary-bootstrap Sharpe CI (`analysis/significance.py`) — agreed SOL
    lb=720 was the genuine name (`TSMOM_SIGNIFICANCE_FINDINGS.md`).
  - The **universe study** (`run_tsmom_universe.py`) *refuted* the textbook
    "just add more assets" fix: on 11 coins the naive pool (t=0.54) is far weaker
    than the 3-major book (t=2.19) — crypto momentum is asset-heterogeneous
    (SOL/ETH/AVAX carry it; LTC is *anti*-momentum, wf t=-2.74)
    (`TSMOM_UNIVERSE_FINDINGS.md`).
  - **Funding** (the holding cost the turnover-only screen missed for a ~97%-in
    book) is now modelled (`funding_bps`); SOL survives realistic funding,
    breaking only near a worst-case ~0.7 bp/8h (`TSMOM_FUNDING_FINDINGS.md`).
  - **The breakthrough — rebalance cadence.** The screen re-targeted *hourly*
    (~66× turnover/yr), churning the book on vol noise. Rebalancing **daily**
    (`TsmomParams.rebalance`) — the only economically sane choice live — roughly
    *doubles* net Sharpe and flips the verdict to **significant on both
    frameworks**: return-level ETH p=0.015, SOL p=0.007, **3-major book p=0.008**
    (all bootstrap CIs exclude zero, net of 1 bp/8h funding); fold test SOL
    (t=2.18) and BTC (t=2.02) pass at 12 folds where hourly passed *none*
    (`TSMOM_REBALANCE_FINDINGS.md`).
  - **Deployable config: lb=720, vol-target 20%, leverage cap 1.0, rebalance
    daily, on the 3 majors** (SOL strongest, ETH significant, BTC the laggard) —
    the cap barely binds (avg exposure ~0.32×, so 1.0 keeps Sharpe 1.14 vs 1.15
    at 2.0 with no liquidation risk; the −19% max-DD is leverage-invariant,
    `TSMOM_SIZING_FINDINGS.md`) —
    the first config to clear the project's bars on the *pooled* book. Deploy
    stance: measured size, monitor realised funding against the ~0.7 bp/8h
    break-even. Multi-horizon blending (`TsmomParams.lookbacks`) is available but
    dilutes the clean-momentum winners. (`run_tsmom_compare.py`,
    `run_tsmom_validate.py`, `run_tsmom_universe.py`, `run_tsmom_significance.py`.)
- **Delta-neutral funding-rate arb (`strategy/funding_arb.py`) — refuted at real
  costs.** Mean funding (~0.14-0.23 bp/interval on OKX BTC/ETH/SOL) is far below
  the ~30 bp two-leg round-trip cost, so threshold entry churns and bleeds ~-12%
  APR; only a hold-forever variant could work, and its 1.5-2.5% gross carry dies
  under borrow cost. (`data/download_funding.py`, `results/FUNDING_ARB_FINDINGS.md`.)
- **BTC-ETH Kalman statistical arbitrage (`strategy/stat_arb.py`) — refuted on 1h.**
  The Kalman dynamic-hedge-ratio / z-score machinery is correct (profitable on
  synthetic cointegrated data), but on real BTC-ETH 1h every config loses
  (OOS Sharpe -0.6 to -8.9): the pair doesn't mean-revert fast enough to beat
  two-leg costs. Would need finer frequency or a cointegration gate.
  (`run_statarb_compare.py`, `results/STATARB_FINDINGS.md`.)
- **Cross-sectional momentum — XSMOM (`strategy/xsmom.py`) — refuted.** The
  dollar-neutral complement to TSMOM (rank the universe daily, long top-N / short
  bottom-N). On the same 11-asset universe and significance machinery: the
  dollar-neutral book is not significant at any lookback (best HAC p=0.17) with
  73–85% drawdowns (the short leg is toxic — crypto losers squeeze); the
  long-only variant (Sharpe 0.95) is statistically *indistinguishable from
  equal-weight buy & hold* (0.88) — just long-crypto beta, no selection edge —
  with a −86% drawdown. Timing the trend works on crypto (TSMOM, −19% DD);
  ranking names against each other does not. (`run_xsmom_compare.py`,
  `results/XSMOM_FINDINGS.md`.)

- **Alternative data beyond price bars (`NEW_DATA_SOURCES_FINDINGS.md`) — one
  small signal, two refutations.** Three free/keyless feeds, same HAC/bootstrap/
  holdout discipline. **Implied vol (Deribit DVOL, `data/download_dvol.py`)** is
  the one *genuine* signal — high/rising IV predicts a positive next-day BTC
  return (HAC t≈2.5–2.9, p<0.02; the crypto VIX-spike-rebound effect), but folding
  it into TSMOM (`strategy/iv_overlay.py`, `run_iv_overlay_compare.py`) is
  Sharpe-neutral (±0.04): r²<1% is too small to lift a book already vol-targeting
  on the correlated realised vol. **Funding-as-sentiment** (multi-year history via
  keyless Binance Vision dumps, `data/download_funding_history.py`) has zero
  next-day predictive power (all p>0.5) — refuted. **On-chain** (Coin Metrics
  community API, `data/download_onchain.py`; Glassnode needs a key) — MVRV and
  exchange net-flow do not survive once a one-day on-chain look-ahead is removed
  (the leak had manufactured a wrong-signed "alpha"). The deploy gate PASSES with
  or without the DVOL overlay (`analysis/tsmom_gate.py --iv-overlay`).

The recurring lesson: high-turnover strategies on 1h crypto bars are
cost-dominated. The one survivor (TSMOM) is directional and only becomes
significant once turnover is cut to a realistic *daily* rebalance — the same
cost discipline that killed the others is what reveals its edge. Even then,
naive breadth (more coins) adds cost faster than alpha; the edge lives in the
3 majors at a long lookback. Richer data (implied vol, funding, on-chain) adds at
most a small, non-additive tilt — price-based trend timing remains the edge.

### Forward test on Bybit testnet, then go live
```bash
python run_forward_test.py --duration-hours 48
# set TESTNET=false in .env, review LIVE_CHECKLIST.md, then:
python run_live.py
```

### Web dashboard (FastAPI)
```bash
pip install fastapi "uvicorn[standard]"
python -m uvicorn app:app --host 127.0.0.1 --port 8080   # then open http://localhost:8080
```
Tabs: live forward testing, EMA backtest/optimization, and a **TSMOM Signal** tab
that surfaces the validated survivor — today's target positions, the historical
book equity curve, and the deploy-gate verdict. Backing endpoints (read the
cached real OHLCV, place no orders):
- `GET /api/tsmom/signal?equity=10000` — today's per-leg targets for the 3-major book
- `GET /api/tsmom/backtest` — book equity curve + headline metrics
- `GET /api/tsmom/gate` — programmatic PASS/FAIL (return-level book + SOL fold bars)

---

## Strategy

### Entry (all conditions must hold)
| Condition | Long | Short |
|-----------|------|-------|
| EMA crossover | Fast EMA(20) crosses above Slow EMA(50) | crosses below |
| HTF trend filter | Price > 4h-resampled EMA(200) | Price < it |
| RSI timing | RSI(14) 40–65 (relaxed to 75 in strong trend) | 35–60 (relaxed to 25) |
| Volume | Volume / 20-bar avg > 1.0 | same |
| ADX (optional, on) | ADX(14) > 25 (trending) | same |
| Volatility filter | ATR%-rank ≤ 0.80 (skip vol spikes) | same |
| Min-edge guard | TP move ≥ 6× est. round-trip cost | same |

### Exit
- **Partial TP**: 50% at 1.5R (maker limit), remainder trails toward 2.0R
- **Adaptive ATR stop**: 1.5×/2.0×/2.5× ATR in low/mid/high-vol regimes
- **Trailing stop**: to breakeven after 2R, then trails at 1× ATR
- **Signal flip / max-hold (optional, off)** market exits

### Risk management
| Parameter | Value |
|-----------|-------|
| Risk per trade | 1% of equity |
| Max open positions | 3 |
| Daily-loss / max-DD circuit breakers | −3% / −10% |
| Portfolio heat cap | 3% total open risk |
| Consecutive-loss pause | 4 losses → 7-day cooldown |
| Correlation discount | −50% size per correlated open position |
| ADX size scaling | up to 1.5× in strong trends |

Position size = `(equity × 0.01 × adx_scale × corr_discount) / stop_distance`, so a stop-out costs ≈ 1% of equity (before scaling).

---

## Cost realism (read this before trusting any backtest number)

The backtester models the costs a live Bybit account actually pays:

- **Fees** — taker 5.5 bps on entries and market exits (SL/signal/eod); maker 2.0 bps on resting take-profit limit exits.
- **Funding** — charged on notional at 00:00/08:00/16:00 UTC for each window held (≈1 bp/8h, conservative two-sided drag). 53% of trades cross ≥1 window.
- **Mark-to-market equity** — equity is sampled every bar (incl. unrealised PnL), so reported drawdown reflects open-position risk, not just realised closes.

**Impact** (10 seeds, 365 d, synthetic): realistic costs cut net return from **+1.36% to ~+0.05%** — costs dominate this strategy's thin edge. Treat any fee-free result as an upper bound.

**Use `sharpe_daily`, not `sharpe`.** The per-trade Sharpe annualises by √(trades/yr) and overstates ~6× because the strategy is only ~2–3% in the market. `metrics()` reports both; `sharpe_daily` (calendar daily returns, √365) is the comparable number.

Configure costs in `config/settings.py` (`TAKER_FEE_BPS`, `MAKER_FEE_BPS`, `FUNDING_BPS`) to match your fee tier.

### Execution-realism layer (opt-in)

Beyond the always-on costs above, `run_backtest(..., realism=RealismParams(...))`
adds four microstructure effects that matter for larger books and high leverage.
All are **OFF by default** — pass a `RealismParams` to enable them (see
`backtest/engine.py`):

- **Market impact** — square-root law `impact = coef·√(size/bar_volume)` adds
  adverse slippage to market (taker) fills scaled by the order's share of each
  bar's volume. Negligible at $10k sizing, material for large books.
- **Partial fills** — a bar absorbs at most `max_vol_fraction · bar_volume`; the
  remainder is carried (VWAP entry) for up to `max_fill_bars` bars then cancelled.
  `Trade.fill_bars` / `requested_size` record the shortfall.
- **Overnight gap risk** — a close→open move beyond `gap_threshold` (default 2%)
  that gaps through a stop or liquidation level fills at the (worse) open, and the
  trade is flagged `Trade.gap_risk`.
- **Liquidation** — at leverage > 1, a position is force-closed at its
  isolated-margin liq price when the bar trades through it before the stop.
  `Trade.liquidated` / `exit_reason="liquidation"` record the event.

`run_realism_compare.py` runs the shipped strategy on real BTC/ETH/SOL with the
full layer on vs. off and **bootstraps the realised returns 1000× for confidence
intervals on Sharpe / max-drawdown**, written into the HTML report.

---

## Evaluation tooling

- `analysis/benchmark.py` — multi-seed harness on the **real engine**; `generator="gbm"` (random walk, measures cost drag) or `"realistic"` (GARCH vol clustering + momentum/mean-reversion + fat tails, tests strategy logic).
- `analysis/significance.py` — return-level significance: Newey-West (HAC) t-stat on the mean, annualised Sharpe, and a stationary-bootstrap Sharpe CI. The higher-power complement to `edge_gate`'s conservative across-fold Sharpe t-ratio. (`run_tsmom_significance.py` applies it to TSMOM.)
- `analysis/tsmom_gate.py` — programmatic go/no-go for TSMOM (the `edge_gate` analog for the deployable book): PASS iff the 3-major book is return-level significant AND SOL clears the fold |t|≥2 bar, net of funding. `python3 -m analysis.tsmom_gate` (exit 0 = PASS).
- `analysis/montecarlo.py` — bootstrap the trade sequence → return/maxDD distribution, P(loss), P(maxDD > threshold).
- `analysis/portfolio.py` — combine per-symbol results into a portfolio view (summed equity, return correlation, diversification benefit).
- `backtest/optimizer.py` — grid search + walk-forward; default objective is `sharpe_daily`.

> Synthetic data cannot validate genuine alpha (a trend strategy can't have edge on a random walk). For real edge measurement, backtest on real history via `run_backtest_csv.py`. Avoid tuning parameters to synthetic results — that's overfitting.

---

## Project structure

```
trader/
├── config/{settings,validate}.py   # parameters + pre-launch config validation
├── data/
│   ├── fetcher.py                  # CCXT OHLCV fetcher (lazy ccxt import)
│   ├── csv_loader.py               # CSV/Parquet loader (no ccxt)
│   └── synthetic.py                # GBM + realistic (GARCH/momentum/fat-tail) generators
├── strategy/{indicators,signals}.py
├── risk/manager.py                 # sizing, heat, correlation, circuit breakers
├── backtest/{engine,optimizer,forward_sim}.py   # engine models fees+funding+MTM
├── analysis/{benchmark,montecarlo,portfolio,report,sensitivity}.py
├── execution/broker.py             # Bybit order execution (lazy ccxt import)
├── live/{trader,state}.py          # live loop (injectable broker) + state persistence
├── run_backtest.py / run_backtest_csv.py / run_forward_test.py / run_live.py
└── LIVE_CHECKLIST.md               # pre-launch go/no-go (READ before live)
```

---

## Live trading parity (important)

The live trader and backtest engine share signal generation and risk logic, but **two differences remain**:

- **No partial TP in live** — `live/trader.py` places a single full-size TP; the backtest uses partial TP. Results will diverge. Either implement reduce-only TP1 management (and test on testnet) or backtest with `partial_tp_enable=False`.
- Live trailing uses the latest close (vs. bar high/low in backtest) — minor.

ADX size scaling and the consecutive-loss / per-symbol-daily-loss breakers are now wired into live. See `LIVE_CHECKLIST.md §7` for the full list.

---

## Testing

```bash
python -m pytest tests/ -q     # 231 tests, ~6s
```

---

## Risk disclosure

⚠️ Live mode trades real money. Crypto is highly volatile and past backtest performance — even net of modeled costs — does not guarantee future results. Start on testnet, then small sizes. Never risk more than you can afford to lose.
