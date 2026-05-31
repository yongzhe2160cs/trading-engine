"""
Tests for the walk-forward ML model layer.

The expanding-split contract is the load-bearing piece for leak-freeness, so it
is tested without needing LightGBM installed. The end-to-end fit/predict test is
skipped automatically when LightGBM is unavailable, so the suite stays green in a
minimal environment while still exercising the real model when the lib is present.
"""

import numpy as np
import pandas as pd
import pytest

from strategy.ml_model import expanding_splits, MLParams, classification_metrics

lgb = pytest.importorskip  # alias for readability below


def test_expanding_splits_are_causal_and_cover_tail():
    n, k = 1000, 8
    splits = list(expanding_splits(n, k, 0.4))
    assert splits, "no splits produced"
    prev_end = None
    for train_end, test_start, test_end in splits:
        # Test block is strictly after the training window — no overlap.
        assert test_start == train_end
        assert test_end > test_start
        assert train_end >= int(n * 0.4)
        if prev_end is not None:
            # Folds are contiguous and non-overlapping in time.
            assert test_start == prev_end
        prev_end = test_end
    # The folds together cover everything from the first train_end to n.
    assert splits[0][0] == int(n * 0.4)
    assert splits[-1][2] == n


def test_expanding_splits_train_grows():
    splits = list(expanding_splits(1000, 5, 0.4))
    train_ends = [s[0] for s in splits]
    assert train_ends == sorted(train_ends)
    assert train_ends[0] < train_ends[-1]


def test_classification_metrics_basic():
    # Perfect predictor: p_up high exactly when y_ret>0.
    oos = pd.DataFrame(
        {
            "y_ret": [0.01, -0.01, 0.02, -0.02, 0.0],
            "p_up": [0.9, 0.1, 0.8, 0.2, 0.5],
        }
    )
    m = classification_metrics(oos, threshold=0.5)
    assert m["n"] == 4  # zero-return row excluded
    assert m["accuracy"] == 1.0


def _synth_stack(n=2500, seed=0):
    """A pooled panel where the label has a faint, learnable dependence on one
    feature, so the model should beat the base rate out-of-sample."""
    from strategy.ml_features import build_features, stack_panel

    rng = np.random.default_rng(seed)
    panels = {}
    for a in ("A", "B"):
        idx = pd.date_range("2022-01-01", periods=n, freq="1h", tz="UTC")
        drift = 0.0005 * np.sign(np.sin(np.arange(n) / 50.0))  # weak momentum
        ret = drift + rng.normal(0, 0.01, n)
        close = 100 * np.exp(np.cumsum(ret))
        df = pd.DataFrame(
            {
                "open": close,
                "high": close * 1.001,
                "low": close * 0.999,
                "close": close,
                "volume": rng.lognormal(5, 0.4, n),
            },
            index=idx,
        )
        panels[a] = build_features(df)
    return stack_panel(panels)


def test_walk_forward_predict_end_to_end():
    pytest.importorskip("lightgbm")
    from strategy.ml_model import walk_forward_predict

    stacked = _synth_stack()
    p = MLParams(n_splits=4, min_train_frac=0.5, n_estimators=60)
    oos, importance = walk_forward_predict(stacked, p)
    # OOS predictions exist, probabilities are valid, importance sums to ~1.
    assert {"p_up", "e_ret", "signal", "asset", "ts"} <= set(oos.columns)
    assert oos["p_up"].between(0, 1).all()
    assert np.isclose(importance.sum(), 1.0, atol=1e-6)
    # Signal is the centred probability.
    np.testing.assert_allclose(
        oos["signal"].to_numpy(), 2.0 * oos["p_up"].to_numpy() - 1.0, rtol=1e-9
    )
    # OOS rows are a subset that starts at/after the first test fold.
    assert len(oos) > 0
    assert len(oos) < len(stacked)


def test_walk_forward_predictions_are_out_of_sample():
    """No OOS row may carry a timestamp from before the first test fold begins —
    a cheap guard that we never reported a training-region bar as OOS."""
    pytest.importorskip("lightgbm")
    from strategy.ml_model import walk_forward_predict

    stacked = _synth_stack(n=2000)
    p = MLParams(n_splits=4, min_train_frac=0.5, n_estimators=40)
    oos, _ = walk_forward_predict(stacked, p)
    n = len(stacked)
    first_test_start = int(n * 0.5)
    earliest_oos_ts = stacked.iloc[first_test_start]["ts"]
    assert oos["ts"].min() >= earliest_oos_ts
