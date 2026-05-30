# Live Trading Pre-Launch Checklist

Before switching from testnet to live trading, work through every item below.
Check off each box only after you have **verified** it — not just read it.

---

## 1. Exchange & API Setup

- [ ] Bybit account is verified (KYC completed)
- [ ] API key created with **Trade** permission only — no withdrawal permission
- [ ] API key IP-whitelisted to your server's static IP
- [ ] `.env` file populated with `BYBIT_API_KEY`, `BYBIT_API_SECRET`
- [ ] `TESTNET=false` set in `.env`
- [ ] API key tested: `python3 -c "from execution.broker import Broker; b=Broker(testnet=False); print(b.get_equity())"`
- [ ] Confirmed the equity returned matches your Bybit account balance

---

## 2. Capital & Risk Parameters

- [ ] Starting capital allocated (recommend ≥ $1,000 USDT for meaningful position sizing)
- [ ] `risk_per_trade = 0.01` (1 % of equity) — do NOT increase without live experience
- [ ] `max_daily_loss = 0.03` (3 % portfolio daily halt) — confirmed acceptable
- [ ] `max_total_dd = 0.10` (10 % max drawdown halt) — confirmed acceptable
- [ ] `max_symbol_daily_loss = 0.02` (2 % per-symbol daily cap) — confirmed acceptable
- [ ] `max_open_trades = 3` confirmed — no more than 3 concurrent positions
- [ ] `max_portfolio_heat = 0.03` (3 % total dollar risk cap) — confirmed acceptable
- [ ] `max_consec_losses = 4` + `consec_loss_cooldown = 168` — after 4 consecutive losses, bot pauses 7 days
- [ ] `adx_size_scale = True` — position size scales up to 1.5× when ADX > 25; verify not over-sizing
- [ ] Minimum position size validated: `risk_amount / max_stop_dist ≥ exchange min_qty`
  - BTC minimum qty on Bybit: 0.001 BTC
  - ETH minimum qty on Bybit: 0.01 ETH
  - At $10,000 equity × 1% risk = $100 risk per trade: verify ATR doesn't make size < min
- [ ] ADX scaling: confirm that when ADX = 50, size ≤ 1.5× normal and not below exchange min_qty

---

## 3. Strategy Validation

> **HARD GATE — run this first.** `python3 -m analysis.edge_gate --dir data/cache`
> must print **PASS** for the symbol(s) you intend to trade. As of the 5.4y
> BTC/ETH/SOL real-data study (2026-05-29) it returns **INSUFFICIENT / NO
> significant edge** for all three: per-symbol trade counts are too low (only
> ~1 fold clears 8 trades) and fold-to-fold Sharpe variance is 3-7× the mean.
> **Do not deploy real capital while the gate fails.** See README "What real
> data actually says" and `run_real_compare.py --rolling`.

- [ ] `analysis.edge_gate` returns **PASS** on the traded symbol (currently FAILS)
- [ ] Walk-forward completed on **real** OHLCV data (`run_real_compare.py --rolling 6`)
- [ ] OOS Sharpe > 0.5 on at least 3 of 5 WFO folds
- [ ] Max drawdown < 15 % in all OOS folds
- [ ] Confirm `long_only=True` (real-data default; shorts are net-negative on BTC/SOL)
- [ ] ADX filter verified active (`adx_filter=True`, `adx_threshold=25.0`)
- [ ] Trailing stop verified active (`trail_enable=True`)
- [ ] Partial TP verified: `partial_tp_enable=True`, `partial_tp1_r=1.5`, `partial_tp2_r=2.0`
- [ ] Volatile percentile filter: `vol_filter=True`, `vol_filter_pct=0.80`
- [ ] Adaptive ATR stop: `atr_sl_adaptive=True` — stop widens in high-vol, tightens in low-vol
- [ ] RSI regime adaptation: `rsi_ob_trending=75.0` fires when `ADX > 25*0.8 = 20`
- [ ] Regime consensus filter: `regime_filter=False` by default — **enable only after verifying
  persistent directional trends in your live data** (set `regime_filter=True, regime_consensus=0.80`)
- [ ] Sensitivity analysis run — confirm chosen params are not in the high-sensitivity zone
  - `atr_sl_mult` and `rsi_ob` are sensitive: WFO-selected values only; now partially mitigated
    by adaptive ATR multiplier and RSI regime adaptation respectively
  - EMA windows and `rsi_os` are stable: defaults acceptable
- [ ] Test suite passes: `python3 -m pytest tests/ -q`
- [ ] Strategy runs correctly on Bybit **testnet** for ≥ 7 days with no errors

---

## 3b. TSMOM strategy validation (the deployable alternative)

> The EMA-cross gate above still **FAILS** and that strategy is not deployable.
> The **TSMOM** strategy (`strategy/tsmom.py`) is the one signal that clears the
> project's significance bars — but only in a specific configuration. Use this
> gate if you intend to deploy TSMOM instead of EMA-cross.

**Deployable config:** lb=720, vol-target 20%, **leverage cap 1.0**, **rebalance
daily (24 bars)**, equal-capital across the **3 majors** (BTC/ETH/SOL).

**HARD GATE — one command (PASS = both bars clear; exit 0):**
```
python3 -m analysis.tsmom_gate --dir data/cache     # the §3b gate, CI-friendly
```
Or run the two bars separately for detail:
```
python3 run_tsmom_validate.py     --dir data/cache --folds 12 --rebalance 24 --funding_bps 1.0
python3 run_tsmom_significance.py  --dir data/cache --rebalance 24 --funding_bps 1.0
```
- [ ] `analysis.tsmom_gate` returns **PASS** (currently PASSES). Combines:
- [ ] Return-level test: the **3-major book** is SIGNIFICANT (HAC p<0.05 **and**
  bootstrap 95% Sharpe CI excludes 0). Latest: p=0.008, CI [+0.35,+1.94].
- [ ] Fold test: **SOL passes** |t|>=2 at 12 folds (latest t=2.18); BTC t=2.02.
- [ ] Funding modelled (`--funding_bps 1.0`, conservative two-sided); confirm
  realised funding stays below the ~0.6–0.8 bp/8h break-even
  (`TSMOM_FUNDING_FINDINGS.md`).
- [ ] Rebalance is **daily**, not hourly — hourly churns turnover and the edge
  disappears (`TSMOM_REBALANCE_FINDINGS.md`).
- [ ] Leverage cap **1.0** — the cap barely binds (avg exposure ~0.32×); do not
  raise it for return (`TSMOM_SIZING_FINDINGS.md`).
- [ ] Plan around the **−19% historical max DD** (leverage-invariant) as an
  acceptable fraction of capital.
- [ ] Universe is the **3 majors only** — widening to more altcoins is refuted
  (`TSMOM_UNIVERSE_FINDINGS.md`).
- [ ] Today's target reviewed: `python3 run_tsmom_signal.py --dir data/cache --equity <E>`
  (target only — does not place orders).
- [ ] TSMOM rebalance dry-run reviewed: `python3 run_tsmom_live.py`
- [ ] TSMOM testnet rebalance verified: `python3 run_tsmom_live.py --execute`

> TSMOM uses its own continuous daily-rebalance executor (`run_tsmom_live.py`);
> it does not route through the EMA engine's discrete SL/TP model. Mainnet
> execution requires `--mainnet --confirm-live YES`.

---

## 4. Execution & Connectivity

- [ ] `run_dryrun.py` produces expected output (no exceptions, reasonable trade sizes)
- [ ] `run_dryrun_multi.py` produces expected output for BTC + ETH simultaneously
- [ ] Order placement tested on testnet: limit buy + SL + TP attached in single order
- [ ] `broker.update_stop_loss()` tested on testnet: SL actually moves on the exchange
- [ ] Graceful shutdown tested: `SIGTERM` stops the loop cleanly after current tick
- [ ] Re-start tested: bot recovers position state from `data/cache/live_state.json` on startup
  - `live/state.py` saves state atomically after every open/close/SL update
  - On restart: `LiveTrader.__init__` calls `load_state()` and restores entry/SL/trail fields
  - Verify: kill the bot mid-position, restart, confirm position is correctly restored
- [ ] Pending limit-order recovery tested: restart with an unfilled entry, confirm
  no duplicate order is submitted and the order is cancelled after its TTL
- [ ] Exchange outage tested: position-query errors preserve local state and do
  not mark a live position closed
- [ ] Pending close timeout tested: a close still visible after five minutes
  halts trading and raises a critical manual-review alert
- [ ] Offline close reconciliation tested: positions closed while the bot was
  down are conservatively counted as losses until fill PnL is reviewed

---

## 5. Infrastructure

- [ ] Running on a stable server (VPS, not your laptop) with UPS or cloud uptime guarantee
- [ ] Bot auto-restarts on crash (systemd unit or supervisord configured)
- [ ] Server timezone set to UTC
- [ ] Disk space sufficient for log files (logs rotate daily, keep 30 days)
- [ ] Internet latency to Bybit API < 100 ms measured (`ping api.bybit.com`)
- [ ] Monitoring: health check endpoint or heartbeat logged every tick
- [ ] Alert channel configured (Telegram / email) for:
  - Circuit breaker triggered
  - Order placement failure
  - Unexpected exception in `_tick()`
  - Bot restart

---

## 6. Data & Feeds

- [ ] `data/cache/` parquet files present and up-to-date for all symbols
- [ ] Data fetch tested on live endpoint (not testnet): candle count > 8,700 for 1-year BTC 1h
- [ ] Verified incremental cache update works (re-run fetcher, confirm only new bars appended)
- [ ] Clock sync: server NTP confirmed (`timedatectl status` shows synchronized)

---

## 7. Known Limitations to Accept Before Going Live

> These are open issues in the current codebase. Accept and document each, or fix before launch.

- [ ] **Position state persistence implemented** — `live/state.py` saves/loads JSON on every
  state change. Verify the JSON round-trip works in your environment before going live.
  Test: `python3 -c "from live.state import save_state, load_state, clear_state; ..."`.

- [ ] **Single-symbol position limit** — `RiskManager` only supports one position per symbol.
  If a signal fires again while a position is open, it is silently skipped (correct).
  But the `can_trade()` check does not distinguish "position already open in this symbol"
  from "max_open_trades portfolio cap hit". Review log output to confirm behavior.

- [ ] **Bybit SL/TP are conditional market orders** — in fast-moving markets, SL fill price
  may deviate from `sl_price` by more than 5 bps (the assumed slippage in backtest).
  The adaptive ATR stop widens stops in high-vol, which partially mitigates this. Still,
  accept or increase `SLIPPAGE_BPS` before running live.

- [ ] **HTF 4h trend computed from 1h data resample** — is slightly different from the true
  4h candle data on Bybit (due to how Bybit builds 4h candles vs pandas resample).
  Acceptable difference but worth monitoring for first 30 days.

- [ ] **⚠️ CRITICAL — Partial TP is NOT implemented in the live trader.** The backtest
  engine exits 50% at TP1 (1.5R) and trails the remainder to TP2 (2.0R); the live trader
  (`live/trader.py`) only places a single full-size TP at `atr_tp_mult` (3R) plus a trailing
  SL — i.e. it behaves like `partial_tp_enable=False`. **Live results will diverge from the
  backtest**, which depends heavily on partial TP. Either (a) implement reduce-only TP1
  order management in `LiveTrader._process_symbol` and verify on testnet, or (b) re-run the
  backtest with `partial_tp_enable=False` so your expectations match live behaviour.

- [ ] **⚠️ CRITICAL — Backtest cost assumptions must match your Bybit fee tier.** The engine
  now models fees + funding (`TAKER_FEE_BPS=5.5`, `MAKER_FEE_BPS=2.0`, `FUNDING_BPS=1.0`).
  Realistic costs cut synthetic net return from +1.36% to ~+0.05% — costs dominate. Verify
  these match your actual VIP tier and recent funding rates, or the backtest overstates edge.
  Compare reported `sharpe_daily` (not the per-trade `sharpe`, which overstates ~6× at the
  strategy's ~2-3% market exposure).

- [ ] **ADX size scaling now applied live** (fixed) — `LiveTrader` passes the bar ADX to
  `size_position`. Confirm live order sizes match `run_backtest` sizing on the same candles.

- [ ] **Consecutive-loss / per-symbol-daily-loss breakers now wired live** (fixed) — closes
  call `record_trade_result`/`record_trade_pnl` with a close-price PnL estimate. The estimate
  drives the breakers; authoritative PnL is account equity. Verify the breakers actually halt
  after N losses in a testnet dry run.

- [ ] **ADX-based position scaling may over-size in very strong trends** — when ADX > 50,
  size can reach 2× normal (capped at 1.5× by default). Verify minimum fill requirements
  are still met and that over-sized positions don't violate your notional exposure limits.

- [ ] **Regime filter disabled by default** — `regime_filter=False`. Enable it manually
  after ≥ 30 days of real-data observation to confirm persistent directional regimes exist.

---

## 8. Go/No-Go Criteria

All of the following must be true before switching to live:

| Criterion | Target | Status |
|---|---|---|
| **Edge gate — EMA** (`analysis.edge_gate`) | **PASS** (currently FAILS — blocks EMA deploy) | [ ] |
| **Edge gate — TSMOM** (`analysis.tsmom_gate`, §3b) | **PASS** — book return-level sig + SOL fold |t|≥2 (currently PASSES) | [ ] |
| Testnet run duration | ≥ 7 days without crash | [ ] |
| OOS Sharpe (real data WFO) | ≥ 0.5 mean, t-ratio ≥ 2 | [ ] |
| OOS max drawdown | EMA < 15 %/fold · TSMOM plan for −19% book DD | [ ] |
| API key permissions | Trade-only, IP-whitelisted | [ ] |
| Circuit breakers tested | Daily loss, DD, consec-loss, portfolio heat | [ ] |
| Position persistence | `live/state.py` round-trip verified | [ ] |
| Alert channel | Telegram fallback-to-log verified | [ ] |
| Test suite | `pytest tests/ -q` → all pass, ≤ 4 skip | [ ] |
| TSMOM execution loop | `run_tsmom_live.py --execute` testnet'd | [ ] |

**If any row is not green, do NOT go live.**

---

## 9. First Week Live Protocol

- Start with **reduced size**: set `risk_per_trade = 0.005` (0.5 %) for the first 50 trades
- Review every trade within 24 hours: confirm fill prices match expected, SL/TP attached
- Check equity vs Bybit reported balance once per day — reconcile any discrepancies
- After 50 trades with no system errors, consider restoring `risk_per_trade = 0.01`

---

*Last updated: 2026-05-29 — reflects all features through loop iteration 4*
