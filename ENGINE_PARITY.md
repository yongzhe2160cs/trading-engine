# Dual-Engine Parity & Divergence

This repo has **two** backtest engines. This document explains what each is,
which one is authoritative, where they legitimately differ, and how the parity
test suite (`tests/test_engine_parity.py`) keeps them from silently diverging.

## TL;DR

- **`backtest/` + `strategy/` + `risk/` is the validated, authoritative engine.**
  Every backtest number the dashboard displays comes from
  `backtest.engine.run_backtest`.
- **`core/`'s backtester is a standalone legacy/demo engine.** Its
  `Backtester` + `VATFMRStrategy` are **not** wired into any dashboard route,
  run-script, or the live trader. They are exercised only by their own unit
  tests. The *only* part of `core/` the product actually uses is
  `core.data_manager.DataManager` (live price/candle fetch in `app.py`).
- The two engines **produce different results on the same OHLCV — by design.**
  They use different entry filters and a different (spot vs. perps) cost model.
  A "returns match within 0.1%" assertion would be false; the parity suite
  pins the layers that must *not* diverge and measures the layers that
  intentionally do.

## The two engines

| | `core/` (legacy/demo) | `backtest/` + `strategy/` + `risk/` (validated) |
|---|---|---|
| Entry point | `core.backtester.Backtester.run` | `backtest.engine.run_backtest` |
| Strategy | `core.strategy.VATFMRStrategy` | `strategy.signals.generate_signals` |
| Market model | **Spot**, long/optional-short | **Linear perps** |
| Indicators | EMA, RSI, BB, ATR | EMA, RSI, ATR, ADX, vol-percentile |
| Entry logic | EMA cross **+ Bollinger-band mean-reversion** | EMA cross + trend + **volume ratio** + ADX + vol/edge filters |
| RSI / ATR | **simple rolling mean** | **Wilder EWM** (`com = period − 1`) |
| Take-profit | single TP at `risk_reward_ratio` | **partial TP1/TP2** + breakeven + ATR trail |
| Costs | fee `0.1%`, slippage `5 bps` | taker/maker bps, **funding**, slippage, market impact |
| Extras | — | liquidation, gap risk, **dynamic-risk overlays** (VaR/DD/vol/corr) |
| Used by dashboard? | **No** (backtester); `data_manager` only | **Yes** — all displayed backtest numbers |

### Why `core/` still exists

`core/` shipped with the original glassmorphic dashboard (commit `bb98cd5`).
The dashboard's `/api/backtest` route was later pointed at the validated
`backtest.engine.run_backtest` (see `app.py`, comment *"Execute historical
backtester from copied modules"*), leaving `core/`'s backtester orphaned.
`core.data_manager.DataManager` was kept because the live loop uses it for
ticker/candle fetch.

`core/backtester.py`, `core/strategy.py`, `core/optimizer.py`, and
`core/live_engine.py` are therefore **display-irrelevant legacy code**: keep
them for reference/their tests, but never trust their numbers as validated and
never surface them in the product without re-running the parity evaluation.

## Intentional differences (do **not** "fix" these to match)

1. **Market model** — spot (core) vs. linear perps with funding (validated).
2. **Entry filters** — core adds Bollinger mean-reversion entries and lacks the
   validated engine's volume/ADX/vol-percentile/min-edge filters, so it trades
   far more often (e.g. 61 vs. 12 trades on the suite's fixture).
3. **RSI / ATR smoothing** — simple rolling mean (core) vs. Wilder EWM
   (validated). Pinned by `TestIndicatorParity.test_rsi_atr_differ_by_design`.
4. **Take-profit structure** — single TP (core) vs. partial TP1/TP2 + ATR
   trailing (validated).
5. **Cost model** — flat fee/slippage (core) vs. taker/maker bps + funding +
   optional market-impact/liquidation/gap realism (validated).

If you ever change one of these to align with the other, update this file and
the corresponding pin in `tests/test_engine_parity.py`.

## What the parity suite guarantees

`tests/test_engine_parity.py` runs in CI on every push/PR (`pytest tests/`).

| Class | Guarantee |
|---|---|
| `TestArchitectureContract` | Dashboard sources backtest numbers from `backtest.engine`, never `core`; the legacy backtester stays unwired. **This is the real silent-divergence guard.** |
| `TestMetricDefinitionParity` | Fed the same equity curve, both engines return the same Sharpe (daily, √365-annualised) and max-drawdown (`max((peak−equity)/peak)`). A metric can't mean two things. |
| `TestIndicatorParity` | Shared EMA is bit-for-bit identical; RSI/ATR differ exactly as documented. |
| `TestCashConservation` | Both engines: flat at end ⇒ `final_equity == initial + Σ net_pnl`. No cash leak. |
| `TestEndToEndDivergence` | Both produce coherent, shape-compatible metrics; the (intentional) divergence is real and printed to CI logs. |

## If you need true numeric parity

You would have to neutralise every intentional difference above (same market
model, same entry set, same smoothing, same TP structure, same costs). That is
a strategy-rewrite, not a config flag. Until then, treat
`backtest.engine.run_backtest` as the single source of truth.
