"""
Tests for data/synthetic.py — verify the generators produce valid OHLCV and
that the realistic generator actually exhibits the stylised facts it claims
(volatility clustering + return autocorrelation).
"""
import numpy as np
import pandas as pd
import pytest

from data.synthetic import make_gbm_series, make_realistic_series


def _autocorr(x, lag=1):
    x = np.asarray(x)
    x = x - x.mean()
    denom = np.sum(x * x)
    if denom == 0:
        return 0.0
    return np.sum(x[:-lag] * x[lag:]) / denom


class TestValidOhlcv:
    @pytest.mark.parametrize("gen", [make_gbm_series, make_realistic_series])
    def test_shape_and_columns(self, gen):
        df = gen(days=30, seed=1)
        assert list(df.columns) == ["open", "high", "low", "close", "volume"]
        assert len(df) == 30 * 24
        assert isinstance(df.index, pd.DatetimeIndex)
        assert str(df.index.tz) == "UTC"

    @pytest.mark.parametrize("gen", [make_gbm_series, make_realistic_series])
    def test_ohlc_consistency(self, gen):
        df = gen(days=60, seed=2)
        assert (df["high"] >= df["low"]).all()
        assert (df["high"] >= df["close"]).all()
        assert (df["low"] <= df["close"]).all()
        assert (df["close"] > 0).all()
        assert (df["volume"] > 0).all()

    def test_seed_determinism(self):
        a = make_realistic_series(days=20, seed=5)
        b = make_realistic_series(days=20, seed=5)
        pd.testing.assert_frame_equal(a, b)


class TestStylisedFacts:
    def test_volatility_clustering(self):
        """Squared returns should be positively autocorrelated (GARCH effect)."""
        df = make_realistic_series(days=400, seed=3)
        ret = np.log(df["close"]).diff().dropna().values
        ac_sq = _autocorr(ret ** 2, lag=1)
        assert ac_sq > 0.05, f"no vol clustering: ac(r^2)={ac_sq:.3f}"

    def test_realistic_has_more_vol_clustering_than_gbm(self):
        r = make_realistic_series(days=400, seed=8)
        g = make_gbm_series(days=400, seed=8)
        ret_r = np.log(r["close"]).diff().dropna().values
        ret_g = np.log(g["close"]).diff().dropna().values
        assert _autocorr(ret_r ** 2) > _autocorr(ret_g ** 2)

    def test_fat_tails(self):
        """Student-t innovations → excess kurtosis vs the normal (3)."""
        df = make_realistic_series(days=400, seed=4, df_t=4.0)
        ret = np.log(df["close"]).diff().dropna().values
        ret = (ret - ret.mean()) / ret.std()
        kurt = np.mean(ret ** 4)
        assert kurt > 3.5, f"kurtosis {kurt:.2f} not fat-tailed"


@pytest.mark.parametrize("gen", [make_gbm_series, make_realistic_series])
@pytest.mark.parametrize(
    ("kwargs", "label"),
    [
        ({"days": 0}, "days"),
        ({"days": 3651}, "days"),
        ({"days": True}, "days"),
        ({"start_price": float("nan")}, "start_price"),
        ({"start_price": 0}, "start_price"),
        ({"seed": -1}, "seed"),
        ({"seed": True}, "seed"),
    ],
)
def test_rejects_invalid_shared_generator_controls(gen, kwargs, label):
    with pytest.raises(ValueError, match=label):
        gen(**kwargs)


@pytest.mark.parametrize(
    ("kwargs", "label"),
    [
        ({"momentum": 1}, "momentum"),
        ({"momentum": float("nan")}, "momentum"),
        ({"reversion": -1}, "reversion"),
        ({"df_t": 2}, "df_t"),
        ({"df_t": float("inf")}, "df_t"),
    ],
)
def test_rejects_invalid_realistic_generator_controls(kwargs, label):
    with pytest.raises(ValueError, match=label):
        make_realistic_series(**kwargs)
