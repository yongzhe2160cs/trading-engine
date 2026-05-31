"""
Gradient-boosting next-period return predictor with strict, leak-free
time-series cross-validation.

Design choices, and the discipline behind each (mirrors the TSMOM validation):

  * **Expanding-window walk-forward, never k-fold shuffle.** A shuffled CV on a
    time series leaks the future into the past and inflates every metric. We grow
    the train window and only ever predict on bars *strictly after* the last
    training bar. The pooled panel is sorted by timestamp, so the split is on time
    across all three assets at once — no asset's bar at t leaks into another's
    training fold.

  * **Out-of-sample predictions only.** Each fold predicts the next contiguous
    block of bars it has never seen; we concatenate those OOS predictions into one
    series per asset. Every downstream Sharpe / HAC number is therefore computed on
    genuinely out-of-sample signals — the only honest way to judge an ML signal.

  * **Gradient boosting handles NaN + needs no scaling.** SOL has no DVOL (iv_z is
    NaN); LightGBM routes NaN down a learned default branch, so we do not impute or
    drop those columns. Tree splits are scale-invariant, so no leak-prone global
    standardisation is required.

  * **A warm-up first fold.** The first ``min_train`` bars are training-only (the
    longest feature lookback is 63d, so the early bars are mostly NaN anyway).

Two heads:
  * classifier  -> P(next-bar return > 0); trading signal = 2*P - 1 in [-1, 1]
  * regressor   -> E[next-bar return]; magnitude signal for size-weighting

LightGBM is the backend (installed on demand). The CV, OOS assembly and feature
importance are backend-agnostic enough to swap in XGBoost if ever needed.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from strategy.ml_features import FEATURE_COLUMNS, CATEGORICAL


@dataclass
class MLParams:
    """Hyperparameters for the gradient-boosted (LightGBM) directional model.

    Trains a walk-forward classifier on engineered features to predict next-bar
    direction; ``prob_threshold`` maps the predicted P(up) to a long/short
    signal. Defaults are deliberately regularised for noisy 1h labels.

    Attributes:
        n_splits: Number of walk-forward folds.
        min_train_frac: Fraction of bars the first fold trains on.
        n_estimators: Boosting rounds (trees).
        learning_rate: Shrinkage per round.
        num_leaves: Max leaves per tree.
        max_depth: Max tree depth (-1 = unlimited).
        min_child_samples: Min samples per leaf — strong regularisation.
        subsample: Row subsampling fraction per round.
        colsample_bytree: Feature subsampling fraction per tree.
        reg_lambda: L2 regularisation weight.
        prob_threshold: P(up) above this → long, below → short.
        seed: RNG seed for reproducibility.
        features: Feature columns to train on.
    """
    n_splits: int = 8                 # walk-forward folds
    min_train_frac: float = 0.4       # first fold trains on this fraction of bars
    n_estimators: int = 300
    learning_rate: float = 0.03
    num_leaves: int = 31
    max_depth: int = -1
    min_child_samples: int = 200      # strong regularisation — noisy 1h labels
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    reg_lambda: float = 1.0
    prob_threshold: float = 0.5       # P(up) above this => long, below => short
    seed: int = 0
    features: tuple[str, ...] = field(default_factory=lambda: tuple(FEATURE_COLUMNS))


def _lgb():
    import lightgbm as lgb
    return lgb


def expanding_splits(n: int, n_splits: int, min_train_frac: float):
    """Yield (train_idx_end, test_start, test_end) for an expanding-window
    walk-forward over ``n`` chronologically-sorted rows. Train is always
    [0, train_end); test is [train_end, test_end) — strictly later bars, no
    overlap, no shuffle."""
    start = int(n * min_train_frac)
    if start >= n:
        return
    step = max(1, (n - start) // n_splits)
    train_end = start
    while train_end < n:
        test_end = min(train_end + step, n)
        if test_end <= train_end:
            break
        yield train_end, train_end, test_end
        train_end = test_end


def _fit_one(stacked: pd.DataFrame, p: MLParams, train_end: int,
             test_start: int, test_end: int):
    """Fit classifier+regressor on rows [0, train_end), predict [test_start,
    test_end). Returns (test_slice_index_positions, p_up, e_ret, importances)."""
    lgb = _lgb()
    feats = list(p.features)
    tr = stacked.iloc[:train_end]
    te = stacked.iloc[test_start:test_end]

    # Classifier label: 1 if next-bar return > 0 else 0. Zero-return rows are rare
    # (541/142k) and dropped from *training* only (kept in test for honest PnL).
    y_cls = (tr["y_ret"] > 0).astype(int)
    keep = tr["y_ret"] != 0
    # Calendar features are passed as raw integers with categorical_feature=names.
    # LightGBM then keys each split on the integer VALUE (consistent across folds),
    # not on a per-frame pandas category code — which would silently differ between
    # train and test whenever a fold is missing a weekday/hour.
    cat = [c for c in CATEGORICAL if c in feats]
    Xtr = tr.loc[keep, feats]

    common = dict(n_estimators=p.n_estimators, learning_rate=p.learning_rate,
                  num_leaves=p.num_leaves, max_depth=p.max_depth,
                  min_child_samples=p.min_child_samples, subsample=p.subsample,
                  colsample_bytree=p.colsample_bytree, reg_lambda=p.reg_lambda,
                  subsample_freq=1, random_state=p.seed, n_jobs=-1, verbosity=-1)

    clf = lgb.LGBMClassifier(**common)
    clf.fit(Xtr, y_cls.loc[keep], categorical_feature=cat or "auto")

    reg = lgb.LGBMRegressor(**common)
    reg.fit(Xtr, tr.loc[keep, "y_ret"], categorical_feature=cat or "auto")

    Xte = te[feats]
    p_up = clf.predict_proba(Xte)[:, 1]
    e_ret = reg.predict(Xte)
    imp = pd.Series(clf.feature_importances_, index=feats, dtype=float)
    return te.index.to_numpy(), p_up, e_ret, imp


def walk_forward_predict(stacked: pd.DataFrame, params: MLParams | None = None):
    """Run the expanding-window walk-forward over the pooled panel.

    Returns a DataFrame aligned to the *out-of-sample* rows of ``stacked`` with
    columns [asset, ts, y_ret, fwd_ret, p_up, e_ret, signal], plus a feature-
    importance Series (gain-summed across folds, normalised). ``signal`` is the
    classifier's directional conviction in [-1, 1] (2*P(up) - 1)."""
    p = params or MLParams()
    n = len(stacked)
    rows, imps = [], []
    for train_end, test_start, test_end in expanding_splits(
            n, p.n_splits, p.min_train_frac):
        idx, p_up, e_ret, imp = _fit_one(stacked, p, train_end, test_start, test_end)
        block = stacked.iloc[test_start:test_end][
            ["asset", "ts", "y_ret", "fwd_ret"]].copy()
        block["p_up"] = p_up
        block["e_ret"] = e_ret
        block["signal"] = 2.0 * p_up - 1.0
        rows.append(block)
        imps.append(imp)
    oos = pd.concat(rows, ignore_index=True)
    importance = pd.concat(imps, axis=1).sum(axis=1)
    importance = (importance / importance.sum()).sort_values(ascending=False)
    return oos, importance


def classification_metrics(oos: pd.DataFrame, threshold: float = 0.5) -> dict:
    """Directional accuracy of the OOS classifier on non-zero-return bars."""
    m = oos[oos["y_ret"] != 0]
    pred_up = m["p_up"] >= threshold
    actual_up = m["y_ret"] > 0
    acc = float((pred_up == actual_up).mean()) if len(m) else float("nan")
    base = float(actual_up.mean()) if len(m) else float("nan")
    return {"n": int(len(m)), "accuracy": acc, "base_rate_up": base,
            "edge_vs_base": acc - max(base, 1.0 - base)}
