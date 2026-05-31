# ML Return Predictor — Gradient Boosting on Engineered Features

A LightGBM next-period return predictor trained on the engine's own features,
held to the **same statistical discipline as the TSMOM validation** (strict
expanding-window walk-forward, out-of-sample-only signals, Newey-West HAC t-test,
stationary-bootstrap Sharpe CI, recent holdout, leak-free construction). All code
is reproducible from `run_ml_signal_compare.py`.

## TL;DR verdict — REFUTED

| Book (OOS 2023-03 → 2026-05, BTC+ETH+SOL) | Sharpe | HAC p | boot 95% CI | full ret | maxDD | 12mo holdout |
|---|---|---|---|---|---|---|
| **TSMOM baseline** (lb=720, 24h hold) | **+0.87** | 0.117 | [−0.20, +1.88] | **+55.6%** | −18.6% | +5.0% |
| **ML signal, 24h hold** (deploy cadence) | **−1.87** | 0.001 | [−3.01, −0.72] | −61.0% | −62.4% | −25.1% |
| **ML signal, 1h hold** (native horizon) | **−17.49** | 0.000 | [−19.39, −15.78] | −100.0% | −100.0% | −95.6% |

**The gradient booster does NOT add deployable edge.** The directional classifier
is *statistically* better than a coin flip — **52.99% OOS accuracy vs a 50.65%
base rate** (a +2.35% edge, which on n=84,948 bars is many standard errors from
zero) — but that micro-edge **does not survive translation into PnL**: traded
apples-to-apples against TSMOM (same vol-targeting, same fee/slippage/funding), the
ML book has a **significantly negative** Sharpe. This is the textbook
*accuracy ≠ profitability* failure: the model is right slightly more often, but on
the small moves, and wrong on the moves that matter.

Per the project's deploy discipline, **the ML signal is not integrated as an active
trading mode.** The research code is kept (reproducible, leak-tested) as the record
of the refutation — exactly how funding-arb, XSMOM and on-chain were handled.

---

## 1. Features (`strategy/ml_features.py`)

All per-asset, scale-free (so the three majors pool into one training set), and
**every column at bar t uses only information available by the close of t** — the
same information set the TSMOM position at t already uses.

| Feature | Construction | Leak guard |
|---|---|---|
| `tsmom_{24,120,504,1512}` | trailing log return over 1d/5d/21d/63d | backward shift only |
| `tsmom_sign_*` | sign of the above (textbook TSMOM signal) | — |
| `rvol_{24,72,168,336}` | annualised realised vol, rolling windows | right-edge rolling |
| `iv_z` | causal expanding z-score of Deribit DVOL | as-of ffill; expanding mean/std |
| `funding`, `funding_z` | as-of funding rate + its expanding z | as-of ffill (8h cadence) |
| `vol_ratio` | volume / trailing-20-bar mean volume | trailing mean |
| `ret_1`, `ret_24` | trailing 1h / 24h simple return | backward |
| `dow`, `hour` | calendar (categorical) | deterministic |

**Label:** sign and magnitude of the **next** bar's return (`close_{t+1}/close_t−1`)
— the only forward-looking line in the file. DVOL exists only for BTC/ETH (SOL's
`iv_z` is NaN; LightGBM routes NaN natively).

**Leak-freeness is unit-tested** (`tests/test_ml_features.py`) by a
*truncation-invariance* assertion: features computed on the full series must agree
bar-for-bar with features computed on a series truncated at T<n. Any peek at a
future bar would change an earlier value and fail the test.

## 2. Model & cross-validation (`strategy/ml_model.py`)

* **LightGBM** classifier (P(next return > 0)) + regressor (E[next return]),
  strongly regularised (`min_child_samples=200`, subsample/colsample 0.8, L2=1.0)
  for noisy 1h labels.
* **Expanding-window walk-forward**, 8 folds, never a shuffled k-fold. Train is
  always `[0, train_end)`; each fold predicts the next contiguous, never-seen block
  `[train_end, test_end)`. The pooled panel is sorted by timestamp, so the split is
  on time across all three assets at once — no asset's bar at t leaks into another's
  training fold.
* **Out-of-sample predictions only** are concatenated and traded. There is no
  in-sample Sharpe anywhere in the report.

## 3. Trading test (`run_ml_signal_compare.py`)

The OOS signal is traded with the **same vol-targeting and the same costs** as the
deployable TSMOM book (lb=720, lev cap 1.0, fee+slippage on turnover, funding on
held notional). The *only* thing that differs between the "ml" and "tsmom" books is
the **direction** decision — isolating the ML edge from sizing/cost artefacts.
Both are judged over the identical OOS window, full-period and on a 12-month
pseudo-live holdout, by `analysis.significance` (the deploy gate's own machinery).

Two horizons are reported because the model predicts **1 bar ahead** but the deploy
book **holds 24 bars**:
* **24h hold** (deploy cadence): a 1-bar prediction held stale for a day. `hour` is
  the model's single most important feature, so a fixed-hour prediction held 24h is
  a horizon mismatch — and it loses heavily.
* **1h hold** (native horizon): the model traded at the horizon it was trained on,
  where hourly direction flips incur full turnover costs every bar.

Neither has a positive, significant Sharpe. The refutation is robust to horizon.

## 4. Feature importance (gain, summed across folds)

```
hour          18.8%   <- dominant, and a red flag: intraday seasonality, not alpha
ret_1          7.8%
vol_ratio      6.8%
tsmom_1512     6.8%
tsmom_24       6.8%
tsmom_120      6.6%
dow            6.5%
funding_z      5.9%
tsmom_504      5.8%
iv_z           5.2%
rvol_24        4.7%
rvol_336       4.5%
```

`hour` dominating is itself diagnostic: the model leans on **intraday calendar
seasonality** rather than a persistent return-predictive structure. Such
seasonality is exactly the kind of pattern that is (a) statistically detectable in
a large sample and (b) too small and too unstable to trade net of costs — which is
precisely what the PnL test shows. The genuine price/vol features (TSMOM lookbacks,
realised vol) and the one previously-validated alt-data signal (`iv_z`) contribute,
but not enough to overcome costs and the move-magnitude problem.

## 5. Reproduce

```bash
# Models live in a dedicated Python 3.11 venv (LightGBM/scikit-learn have no
# prebuilt wheels for this repo's Python 3.14 interpreter).
python3.11 -m venv .venv-ml
.venv-ml/bin/pip install --only-binary=:all: numpy pandas lightgbm scikit-learn python-dotenv pytest

# Deploy-cadence (24h hold) and native (1h hold) comparisons:
.venv-ml/bin/python run_ml_signal_compare.py --dir data/cache
.venv-ml/bin/python run_ml_signal_compare.py --dir data/cache --ml-rebalance 1

# Tests (leak-freeness + walk-forward contract):
.venv-ml/bin/python -m pytest tests/test_ml_features.py tests/test_ml_model.py -q
```
