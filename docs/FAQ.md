# FAQ

Common questions about the trading engine — the strategy, the research conclusions, the
mechanics, and operations. Where a fuller answer exists, this points you to it.

---

## Strategy & edge

### What does this engine actually trade?

A **Time-Series Momentum (TSMOM)** book on BTC/ETH/SOL perpetual futures (Bybit), on 1h
candles, rebalanced **daily**. It goes long when an asset's trailing 30-day return is
positive and short when negative, sizing each position by inverse realised volatility
(vol-targeting). See [`SIGNAL_GUIDE.md`](SIGNAL_GUIDE.md).

### Isn't there also an EMA-crossover strategy in here?

Yes — it was the original strategy (`strategy/signals.py`) and a lot of the infrastructure
(`backtest/engine.py`, the `RiskManager`, the live trader) was built around it. But **it
was refuted on real data**: ~zero deployable edge after costs, far too few trades per
symbol to be statistically significant. It remains in the codebase as a well-tested
*measurement instrument* and for the dry-run/paper tooling, but **do not deploy it with
real money.** TSMOM is the deployable book.

### Why should I believe TSMOM has a real edge when everything else was refuted?

Because the bar was set deliberately high and TSMOM is the first thing to clear it. The
deploy gate (`analysis/tsmom_gate.py`) requires **two independent significance
frameworks** to pass simultaneously, net of conservative funding:

1. Newey-West HAC `p < 0.05` **and** a bootstrap Sharpe CI excluding 0 on the book's daily
   returns (high power).
2. SOL clearing `|t| ≥ 2` across 12 folds (conservative robustness).

The edge survives realistic funding, the lookback sits on a significant *plateau* (not a
fished peak), 21/24 rebalance hours are significant, and shorts *contribute*. It's modest
(Sharpe ~1.1) and concentrated in SOL — but it's real. See [`STRATEGY.md`](../STRATEGY.md).

### What return / drawdown should I expect?

Roughly **Sharpe ~1.1** on the 3-major book net of conservative funding, with a historical
**~−19 % max drawdown**. The drawdown is a property of the *signal* and is invariant to
the leverage cap. Past performance is not a promise; size accordingly.

### Why only BTC/ETH/SOL? Wouldn't more assets diversify better?

**Widening the universe is refuted.** Adding 8 more liquid perps *lowered* the book t-stat
(`0.54` vs `2.19`). Crypto momentum is asset-heterogeneous: SOL/ETH/AVAX carry it, LTC is
anti-momentum, others are negative. Even a leak-free walk-forward filter only reached
`t=0.93`. More assets ≠ more edge here. See [`SIGNAL_GUIDE.md`](SIGNAL_GUIDE.md) §6.

### What about funding arbitrage, stat-arb, ML signals, on-chain data, sentiment…?

All refuted, and the refutations are documented (that's the point of the project):

| Idea | Verdict | Where |
| --- | --- | --- |
| Funding arbitrage | Refuted | `strategy/funding_arb.py`, strategies memory |
| BTC-ETH Kalman stat-arb | Refuted | `strategy/stat_arb.py` |
| Cross-sectional momentum (XSMOM) | Refuted (just beta, −85 % DD) | `strategy/xsmom.py` |
| LightGBM ML predictor | Refuted (52.99 % acc, Sharpe −1.87) | [`ML_SIGNAL_FINDINGS.md`](../ML_SIGNAL_FINDINGS.md) |
| DVOL implied vol overlay | Real but Sharpe-neutral | [`NEW_DATA_SOURCES_FINDINGS.md`](../NEW_DATA_SOURCES_FINDINGS.md) |
| Fear & Greed, Google Trends, BTC.D, net-flow, weekend effect | Refuted | [`CRYPTO_ALPHA_FINDINGS.md`](../CRYPTO_ALPHA_FINDINGS.md) |
| TSMOM signal enhancements (skip/decay/multiscale/regime) | Refuted | [`TSMOM_ENHANCEMENT_FINDINGS.md`](../TSMOM_ENHANCEMENT_FINDINGS.md) |
| Session-8 combinations (vol-regime, x-asset, HMM, session, vol-of-vol) | Refuted | session-8 memory |

A documented negative result is a real deliverable — it stops you from re-treading dead
ground.

---

## Signal mechanics

### Why didn't my live position change when the signal flipped?

The position only updates on the **daily rebalance bar** (`rebalance=24` on 1h). On every
other bar it's forward-filled (held). Check the `asof` timestamp against your rebalance
hour. This is intentional — hourly re-targeting churns the book on vol noise.
See [`SIGNAL_GUIDE.md`](SIGNAL_GUIDE.md) §2.3.

### Why is my position usually well below the leverage cap?

Crypto realises 40–80 % annualised vol; vol-targeting to 20 % wants `< 0.5×` notional most
of the time, so the cap (`max_leverage`) rarely binds. Average exposure is ~0.32×. This is
why `max_leverage=1.0` and `2.0` give near-identical results — deploy at 1.0 for zero
liquidation risk.

### Why log returns and `shift(-1)` everywhere?

Log space for numerically stable, additive returns; `shift(-1)` so the position decided at
the **close of bar t** earns the return realised over **t→t+1**. You never earn the return
of the bar that *formed* the signal — that's what makes the backtest leak-free. A
truncated-run property test guards it.

### Is the lookback of 720 overfit?

No — it sits on a significant **plateau** (~600–840 bars, peaking ~720), decaying smoothly
outside it. Short (≤14d) and very-long (≥50d) lookbacks fail. 720 is central, not
peak-fished.

---

## Risk & sizing

### How much do I lose if a stop is hit?

Approximately `risk_per_trade` of equity (default **1 %**) — that's the whole point of the
fixed-fractional sizing: `contracts = (equity × risk_per_trade) / stop_distance`. Slippage
can make it slightly worse. See [`RISK_GUIDE.md`](RISK_GUIDE.md) §1.

### What stops trading automatically?

Circuit breakers in `can_trade()`: daily loss > 3 %, drawdown > 10 %, portfolio heat > 3 %,
≥ 4 consecutive losses, per-symbol daily loss > 2 %, or ≥ `max_open_trades` open. The
daily-loss and drawdown breakers **latch** — they stay tripped until an operator calls
`resume()`. See [`RISK_GUIDE.md`](RISK_GUIDE.md) §5.

### What are the "dynamic-risk overlays" and should I turn them on?

Four opt-in sizing modifiers (VaR cap, drawdown de-risk, vol-regime, correlation), all
**off by default**. They're validated tools, not mandatory. Note the vol-regime overlay is
**refuted as an addition to TSMOM** (which is already vol-targeted). See
[`RISK_GUIDE.md`](RISK_GUIDE.md) §4 and [`DYNAMIC_RISK_FINDINGS.md`](../DYNAMIC_RISK_FINDINGS.md).

### Why is funding treated as such a big deal?

TSMOM is *always in the market*, so it pays funding every 8h on its held notional — a cost
turnover-based accounting misses entirely. A trend follower tends to sit on the crowded
side that *pays*. The edge survives *realistic* funding (observed ~0.14–0.23 bp/8h) but is
fragile near the worst case (~1.0 bp). The system tracks realised funding against a ~0.7
bp/8h break-even and alerts on overshoot. See [`RISK_GUIDE.md`](RISK_GUIDE.md) §7.

---

## Running it

### Do I need API keys to try it?

No. `run_paper.py` runs the strategy against **real live public market data** with a
simulated broker — no keys, no orders. `run_dryrun.py` uses synthetic data and a mock
broker. You only need keys for testnet (Stage 4) and mainnet (Stage 5). See
[`DEPLOYMENT_GUIDE.md`](DEPLOYMENT_GUIDE.md).

### How do I get the historical data?

```bash
python data/download_binance.py --symbols BTCUSDT ETHUSDT SOLUSDT --interval 1h --start 2021-01-01 --out data/cache
```

It pulls keyless OHLCV from the `data-api.binance.vision` mirror (works under
geo-restriction). Files land in `data/cache/` (gitignored, reproducible).

### How do I know it's safe to go live?

Run `python -m analysis.tsmom_gate --dir data/cache` — exit code **0 = PASS**. That, plus a
clean testnet forward test and the [`LIVE_CHECKLIST.md`](../LIVE_CHECKLIST.md), is the
go/no-go. The release pipeline runs the same gate.

### How do I stop it immediately?

`touch data/tsmom.kill` — the daemon flattens the book and stops at the next loop. Then
stop the service. See [`DEPLOYMENT_GUIDE.md`](DEPLOYMENT_GUIDE.md) "Rollback".

### Why does mainnet need `--confirm-live YES`?

Deliberate friction. `TESTNET=true` is the env default, and mainnet execution requires both
`--mainnet` **and** the literal `--confirm-live YES` or the process refuses to start. A
single config slip can't move real money.

### The daemon won't trade and says "stale OHLCV". Why?

It refuses data older than `--max-data-age-hours` (default 2h) as a safety guard. Refresh
your `data/cache/` (re-run the downloader, ideally on a cron) before each rebalance.

---

## Project & development

### Why is there so much markdown / so many `run_*.py` scripts?

This is a *research* engine. Each `run_*.py` is a study; each `*_FINDINGS.md` is its
written-up conclusion. The discipline — hypothesis → leak-free test → significance gate →
written verdict — is the product as much as the trading book is.

### Which backtest engine is authoritative?

`backtest/engine.py`. The `core/` directory is legacy/standalone (only `data_manager` is
still used). A parity suite + [`ENGINE_PARITY.md`](../ENGINE_PARITY.md) guard against
divergence. The TSMOM book uses the vectorised `strategy/tsmom.py` path.

### How do I add a strategy or run the tests?

See [`CONTRIBUTING.md`](CONTRIBUTING.md).

### Where's the single source of truth for the deployed config?

`config.settings.TSMOM_DEPLOY_PARAMS`. Every consumer builds its `TsmomParams` from it.
`run_monthly_reopt.py` rewrites it monthly when a new config clears OOS Sharpe > 0.5 and
the gate (between sentinel markers — keep them intact).

---

*See also:* [`SIGNAL_GUIDE.md`](SIGNAL_GUIDE.md), [`RISK_GUIDE.md`](RISK_GUIDE.md),
[`DEPLOYMENT_GUIDE.md`](DEPLOYMENT_GUIDE.md), [`CONTRIBUTING.md`](CONTRIBUTING.md),
[`STRATEGY.md`](../STRATEGY.md), [`README.md`](../README.md).
