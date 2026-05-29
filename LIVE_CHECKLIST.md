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
- [ ] Minimum position size validated: `risk_amount / max_stop_dist ≥ exchange min_qty`
  - BTC minimum qty on Bybit: 0.001 BTC
  - ETH minimum qty on Bybit: 0.01 ETH
  - At $10,000 equity × 1% risk = $100 risk per trade: verify ATR doesn't make size < min

---

## 3. Strategy Validation

- [ ] Walk-forward optimization completed on **real** OHLCV data (`python3 run_backtest.py`)
- [ ] OOS Sharpe > 0.5 on at least 3 of 5 WFO folds
- [ ] Max drawdown < 15 % in all OOS folds
- [ ] ADX filter verified active (`adx_filter=True`, `adx_threshold=25.0`)
- [ ] Trailing stop verified active (`trail_enable=True`)
- [ ] Sensitivity analysis run — confirm chosen params are not in the high-sensitivity zone
  - `atr_sl_mult` and `rsi_ob` are sensitive: WFO-selected values only
  - EMA windows and `rsi_os` are stable: defaults acceptable
- [ ] Strategy runs correctly on Bybit **testnet** for ≥ 7 days with no errors

---

## 4. Execution & Connectivity

- [ ] `run_dryrun.py` produces expected output (no exceptions, reasonable trade sizes)
- [ ] `run_dryrun_multi.py` produces expected output for BTC + ETH simultaneously
- [ ] Order placement tested on testnet: limit buy + SL + TP attached in single order
- [ ] `broker.update_stop_loss()` tested on testnet: SL actually moves on the exchange
- [ ] Graceful shutdown tested: `SIGTERM` stops the loop cleanly after current tick
- [ ] Re-start tested: bot recovers open position state from exchange on startup
  - **Note:** `LiveTrader` currently does NOT persist position state across restarts.
    On crash-restart, it will re-read open positions from `broker.get_position()`.
    Verify this works correctly or add state persistence before going live.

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

- [ ] **No position state persistence** — if bot crashes mid-position, on restart it will
  call `broker.get_position()` but the in-memory `RiskManager` does not know the
  entry price, SL, or trail state. Trailing stop will restart from scratch.
  *Mitigation: save position state to a JSON file on every state change.*

- [ ] **Single-symbol position limit** — `RiskManager` only supports one position per symbol.
  If a signal fires again while a position is open, it is silently skipped (correct).
  But the `can_trade()` check does not distinguish "position already open in this symbol"
  from "max_open_trades portfolio cap hit". Review log output to confirm behavior.

- [ ] **Bybit SL/TP are conditional market orders** — in fast-moving markets, SL fill price
  may deviate from `sl_price` by more than 5 bps (the assumed slippage in backtest).
  Accept or increase `SLIPPAGE_BPS` before running live.

- [ ] **HTF 4h trend computed from 1h data resample** — is slightly different from the true
  4h candle data on Bybit (due to how Bybit builds 4h candles vs pandas resample).
  Acceptable difference but worth monitoring for first 30 days.

- [ ] **No partial take-profit** — the strategy exits the full position at TP1.
  Potential improvement: exit 50 % at TP1, trail the rest.

---

## 8. Go/No-Go Criteria

All of the following must be true before switching to live:

| Criterion | Target | Status |
|---|---|---|
| Testnet run duration | ≥ 7 days without crash | [ ] |
| OOS Sharpe (real data WFO) | ≥ 0.5 mean | [ ] |
| OOS max drawdown | < 15 % in all folds | [ ] |
| API key permissions | Trade-only, IP-whitelisted | [ ] |
| Circuit breakers tested | Both daily + DD triggers verified | [ ] |
| Position persistence | Documented or fixed | [ ] |
| Alert channel | At least one alert type working | [ ] |

**If any row is not green, do NOT go live.**

---

## 9. First Week Live Protocol

- Start with **reduced size**: set `risk_per_trade = 0.005` (0.5 %) for the first 50 trades
- Review every trade within 24 hours: confirm fill prices match expected, SL/TP attached
- Check equity vs Bybit reported balance once per day — reconcile any discrepancies
- After 50 trades with no system errors, consider restoring `risk_per_trade = 0.01`

---

*Last updated: 2026-05-29*
