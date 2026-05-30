# Dashboard API Reference

The dashboard is a FastAPI app (`app.py`, title *"Antigravity Unified
Algorithmic Trading Engine"*). It serves the static UI from `/` and exposes the
REST endpoints below.

```bash
pip install fastapi "uvicorn[standard]"
python -m uvicorn app:app --host 127.0.0.1 --port 8080
# interactive OpenAPI docs at http://localhost:8080/docs
```

**Base URL:** `http://localhost:8080`

Endpoints fall into two groups:

- **EMA engine** — `/api/backtest`, `/api/optimize`, `/api/forward/*`,
  `/api/settings/save`, `/api/symbols`. Drive the original EMA-crossover strategy
  and the live forward tester. These can fetch from the exchange.
- **TSMOM (validated survivor)** — `/api/tsmom/*`. Read-only views over the
  cached real OHLCV and the deploy gate. **They place no orders.** They require
  `data/cache/` to be populated (`python -m data.download_binance ...`).

All responses are JSON. Errors use standard FastAPI shape: `{"detail": "..."}`
with an HTTP 4xx/5xx status.

---

## Contents

| Method | Path | Purpose |
|--------|------|---------|
| GET | [`/`](#get-) | Serve the dashboard UI |
| GET | [`/api/symbols`](#get-apisymbols) | Available symbols + timeframes |
| POST | [`/api/backtest`](#post-apibacktest) | Run an EMA backtest |
| POST | [`/api/optimize`](#post-apioptimize) | Grid-search optimise (IS) + OOS validate |
| POST | [`/api/forward/start`](#post-apiforwardstart) | Start the live forward tester |
| POST | [`/api/forward/stop`](#post-apiforwardstop) | Stop the forward tester |
| GET | [`/api/forward/status`](#get-apiforwardstatus) | Forward-tester status snapshot |
| POST | [`/api/settings/save`](#post-apisettingssave) | Save exchange API credentials |
| GET | [`/api/tsmom/signal`](#get-apitsmomsignal) | Today's TSMOM target positions |
| GET | [`/api/tsmom/backtest`](#get-apitsmombacktest) | TSMOM book equity curve + metrics |
| GET | [`/api/tsmom/gate`](#get-apitsmomgate) | TSMOM deploy gate PASS/FAIL |

---

## GET `/`

Serves `static/index.html` (the dashboard). Falls back to a minimal HTML page if
the file is absent.

- **Params:** none
- **Response:** `text/html`

---

## GET `/api/symbols`

Lists the symbols and timeframes the UI offers.

- **Params:** none
- **Response:**

```json
{
  "symbols": ["BTC/USDT", "ETH/USDT", "SOL/USDT", "DOGE/USDT"],
  "timeframes": ["15m", "1h", "4h", "1d"]
}
```

---

## POST `/api/backtest`

Runs a single EMA-strategy backtest over a date range, fetching OHLCV via CCXT.

- **Method:** POST · **Body:** `BacktestRequest` (JSON)

| Field | Type | Default | Notes |
|-------|------|---------|-------|
| `symbol` | str | `"BTC/USDT"` | Auto-formatted to Bybit perp (`BTC/USDT:USDT`) |
| `timeframe` | str | `"1h"` | One of the supported TFs |
| `start_date` | str | `"2025-01-01"` | ISO date, UTC |
| `end_date` | str | `"2026-05-01"` | ISO date, UTC |
| `initial_capital` | float | `10000.0` | |
| `ema_fast` | int | `20` | Fast EMA window |
| `ema_slow` | int | `50` | Slow EMA window |
| `atr_multiplier` | float | `2.0` | SL = `atr_multiplier`×ATR; TP keeps 1.5 R:R |
| `rsi_oversold` | int | `35` | |
| `rsi_overbought` | int | `65` | |
| `risk_pc` | float | `0.01` | Risk per trade (fraction of equity) |
| `enable_shorting` | bool | `true` | |

- **Errors:** `400` if fewer than 50 candles in range; `500` on internal error.
- **Response (200):**

```json
{
  "metrics": {
    "initial_capital": 10000.0,
    "final_equity": 10240.5,
    "net_profit_usd": 240.5,
    "net_profit_pc": 2.41,
    "max_drawdown_pc": 7.5,
    "max_drawdown_usd": 750.0,
    "sharpe_ratio": 1.94,
    "sortino_ratio": 2.6,
    "recovery_factor": 0.32,
    "total_trades": 48,
    "win_rate_pc": 58.3,
    "profit_factor": 1.4,
    "avg_trade_pnl_usd": 0.0,
    "avg_trade_duration_seconds": 0,
    "total_fees_usd": 0.0
  },
  "trades": [
    {
      "type": "long",
      "entry_time": "2025-03-04 12:00:00",
      "exit_time": "2025-03-06 08:00:00",
      "entry_price": 61250.0,
      "exit_price": 62980.0,
      "fee": 6.7,
      "net_pnl": 28.4,
      "pnl_pc": 2.82,
      "exit_reason": "tp1"
    }
  ],
  "charts": {
    "equity":   [{"time": 1741089600, "value": 10000.0}],
    "drawdown": [{"time": 1741089600, "value": 0.0}],
    "price":    [{"time": 1741089600, "value": 61250.0}]
  }
}
```

`charts.*.time` are Unix epoch seconds; `drawdown.value` is percent.

---

## POST `/api/optimize`

Grid-searches `StrategyParams` on a 70% in-sample window, then validates the best
parameters on the held-out 30% out-of-sample tail.

- **Method:** POST · **Body:** `OptimizationRequest` (JSON)

| Field | Type | Default |
|-------|------|---------|
| `symbol` | str | `"BTC/USDT"` |
| `timeframe` | str | `"1h"` |
| `start_date` | str | `"2025-01-01"` |
| `end_date` | str | `"2026-05-01"` |
| `initial_capital` | float | `10000.0` |
| `ema_fast_range` | int[] | `[15, 20]` |
| `ema_slow_range` | int[] | `[40, 50]` |
| `atr_mult_range` | float[] | `[1.5, 2.0]` |
| `rsi_low_range` | int[] | `[30, 40]` |
| `rsi_high_range` | int[] | `[60, 70]` |
| `enable_shorting` | bool | `true` |

- **Errors:** `400` if fewer than 100 candles; `500` if the optimizer finds no
  profitable combo.
- **Response (200):**

```json
{
  "best_parameters": {
    "ema_fast_period": 20, "ema_slow_period": 50,
    "atr_multiplier": 2.0, "rsi_oversold": 30, "rsi_overbought": 70
  },
  "in_sample_results": [
    {
      "parameters": {"ema_fast_period": 20, "ema_slow_period": 50,
                     "atr_multiplier": 2.0, "rsi_oversold": 30, "rsi_overbought": 70},
      "metrics": {"net_profit_pc": 14.2, "sharpe_ratio": 1.18,
                  "max_drawdown_pc": 0.0, "total_trades": 36}
    }
  ],
  "out_of_sample_metrics": {
    "initial_capital": 10000.0, "final_equity": 10180.0,
    "net_profit_usd": 180.0, "net_profit_pc": 1.8,
    "max_drawdown_pc": 6.1, "max_drawdown_usd": 0.0,
    "sharpe_ratio": 0.9, "sortino_ratio": 1.2,
    "win_rate_pc": 55.0, "profit_factor": 1.25
  },
  "out_of_sample_trades": [],
  "out_of_sample_charts": {"equity": [{"time": 1741089600, "value": 10000.0}]}
}
```

> Note: the `in_sample_results` Sharpe is the grid-search score; `net_profit_pc`
> there is a synthetic proxy derived from it for display, not a measured return.

---

## POST `/api/forward/start`

Starts the in-process live forward tester (`LiveWebTrader`). If Bybit API keys
are present it runs on **testnet**; otherwise it runs a local **mock paper**
engine. Only one forward tester can run at a time.

- **Method:** POST · **Body:** `ForwardStartRequest`

| Field | Type | Default |
|-------|------|---------|
| `symbol` | str | `"BTC/USDT"` |
| `timeframe` | str | `"1m"` |
| `initial_capital` | float | `10000.0` |

- **Errors:** `400` if a forward tester is already `RUNNING`; `500` on start
  failure.
- **Response (200):**

```json
{"status": "SUCCESS", "message": "Forward test active on BTC/USDT (1m)"}
```

---

## POST `/api/forward/stop`

Stops the running forward tester (idempotent — returns success if already idle).

- **Params:** none
- **Response (200):** `{"status": "SUCCESS", "message": "Forward testing stopped."}`

---

## GET `/api/forward/status`

Returns the current forward-tester snapshot. If none has been started, returns an
`IDLE` placeholder.

- **Params:** none
- **Response (200):**

```json
{
  "status": "RUNNING",
  "symbol": "BTC/USDT",
  "timeframe": "1m",
  "metrics": {
    "initial_capital": 10000.0,
    "current_equity": 10025.0,
    "net_profit_usd": 25.0,
    "net_profit_pc": 0.25,
    "total_trades": 3,
    "win_rate_pc": 66.7,
    "cash": 10025.0,
    "current_price": 61400.0
  },
  "position": null,
  "trades": [],
  "logs": ["..."],
  "charts": {"equity": [], "price": []}
}
```

`status` is one of `IDLE` · `RUNNING` · `STOPPING`. `position` is `null` when
flat, else a position object.

---

## POST `/api/settings/save`

Persists exchange API credentials to environment and the repo-relative `.env`,
then hot-reloads `config.settings`.

- **Method:** POST · **Body:** `SettingsSaveRequest`

| Field | Type | Default |
|-------|------|---------|
| `exchange` | str | `"bybit"` |
| `environment` | str | `"paper"` |
| `api_key` | str | `""` |
| `api_secret` | str | `""` |
| `risk_ratio` | float | `0.01` |
| `default_fee` | float | `0.0015` |
| `slippage` | float | `0.0005` |

- **Response (200):** `{"status": "SUCCESS", "message": "Successfully updated broker to BYBIT. Credentials saved."}`
- **Note:** writes `TESTNET=true` — saving credentials does not enable mainnet.
  ⚠️ Secrets are written to `.env` in plaintext; protect the host.

---

## GET `/api/tsmom/signal`

Today's TSMOM target positions for the deployable 3-major book. **Target only —
places no orders.** Equal-capital split across the majors.

- **Method:** GET · **Query params:**

| Param | Type | Default | Notes |
|-------|------|---------|-------|
| `equity` | float | `10000.0` | Account equity to size against |
| `lookback` | int | `720` | Trailing-return window (bars) |
| `rebalance` | int | `24` | Bars between updates (24 = daily) |

- **Errors:** `404` if `data/cache/` has no cached OHLCV (with the download hint).
- **Response (200):**

```json
{
  "config": {"lookback": 720, "vol_window": 336, "target_vol": 0.20,
             "max_leverage": 1.0, "rebalance": 24},
  "equity": 10000.0,
  "capital_per_leg": 3333.33,
  "legs": [
    {"symbol": "BTC/USDT", "asof": "2026-05-30 00:00:00+00:00",
     "direction": 1.0, "weight": 0.41, "target": 0.41,
     "side": "LONG", "notional": 1366.67},
    {"symbol": "ETH/USDT", "asof": "2026-05-30 00:00:00+00:00",
     "direction": -1.0, "weight": 0.33, "target": -0.33,
     "side": "SHORT", "notional": -1100.0},
    {"symbol": "SOL/USDT", "asof": "2026-05-30 00:00:00+00:00",
     "direction": 0.0, "weight": 0.0, "target": 0.0,
     "side": "FLAT", "notional": 0.0}
  ]
}
```

`target` = `direction × weight` (signed exposure fraction); `notional` =
`capital_per_leg × target` (signed USD). `side` ∈ `LONG` · `SHORT` · `FLAT`.

---

## GET `/api/tsmom/backtest`

Historical performance of the equal-capital 3-major TSMOM book at the deployable
config — headline metrics plus a downsampled (~300-point) equity curve. This is
the track record behind the deploy-gate verdict.

- **Method:** GET · **Query params:**

| Param | Type | Default |
|-------|------|---------|
| `lookback` | int | `720` |
| `rebalance` | int | `24` |
| `funding_bps` | float | `1.0` |
| `initial_equity` | float | `10000.0` |

- **Errors:** `404` if no cached OHLCV; `422` if assets have no overlapping bars.
- **Response (200):**

```json
{
  "config": {"lookback": 720, "rebalance": 24, "funding_bps": 1.0},
  "metrics": {
    "sharpe": 1.15,
    "total_return": 1.84,
    "cagr": 0.21,
    "max_drawdown": -0.19,
    "calmar": 1.1,
    "avg_pairwise_corr": 0.42,
    "n_assets": 3
  },
  "equity": [{"t": "2021-01-08", "v": 10000.0}, {"t": "2021-01-15", "v": 10120.5}]
}
```

`total_return` / `cagr` / `max_drawdown` are fractions (e.g. `-0.19` = −19%).
`equity[].t` is a date string; `equity[].v` the book value.

---

## GET `/api/tsmom/gate`

Programmatic deploy go/no-go for the TSMOM book: PASS iff the 3-major book is
return-level significant **and** SOL clears the fold |t| ≥ 2 bar, net of
conservative funding.

- **Method:** GET · **Query params:**

| Param | Type | Default | Notes |
|-------|------|---------|-------|
| `folds` | int | `12` | Walk-forward folds for the SOL fold test |
| `funding_bps` | float | `1.0` | Conservative funding drag |
| `n_boot` | int | `1000` | Bootstrap iterations (kept modest for responsiveness) |

- **Errors:** `404` if the 3 majors (incl. SOL) aren't all in `data/cache/`.
- **Response (200):**

```json
{
  "passed": true,
  "book_return_level": {
    "sharpe": 1.15,
    "hac_p": 0.008,
    "ci_low": 0.21,
    "ci_high": 1.98,
    "passes": true
  },
  "sol_fold": {"t": 2.18, "verdict": "PASS", "n_folds": 12}
}
```

`passed` is the overall gate. `book_return_level` is the Newey-West HAC result
plus the bootstrap Sharpe CI (`ci_low`/`ci_high`); the book passes when `hac_p <
0.05` and the CI excludes 0. `sol_fold` is the SOL fold-stability t-test.

---

## Notes for clients

- **TSMOM endpoints are deterministic and side-effect-free** — safe to poll.
  They read `data/cache/*.csv` only.
- **EMA `/api/backtest` and `/api/optimize` hit the exchange** via CCXT for OHLCV;
  they are slower and rate-limited by the exchange.
- **`/api/forward/*` is stateful** — a single in-process tester; starting a second
  fails with `400`.
- Epoch timestamps in EMA chart payloads are **seconds**; TSMOM equity uses date
  strings.
