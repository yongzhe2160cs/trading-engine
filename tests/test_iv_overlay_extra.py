"""Extra coverage for strategy/iv_overlay.py — the tilt-mode multiplier and the
mode!='none' net-return path that test_iv_overlay.py doesn't reach."""

from __future__ import annotations

import numpy as np
import pandas as pd

from strategy.iv_overlay import iv_multiplier, tsmom_net_returns_iv
from strategy.tsmom import TsmomParams

P = TsmomParams(lookback=168, vol_window=168, rebalance=24, max_leverage=2.0)


def _series(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2022-01-01", periods=n, freq="1h", tz="UTC")
    ret = rng.normal(0.0002, 0.01, n)
    close = 100 * np.exp(np.cumsum(ret))
    df = pd.DataFrame(
        {"open": close, "high": close * 1.001, "low": close * 0.999, "close": close, "volume": 1.0},
        index=idx,
    )
    dvol = 60 + 10 * rng.standard_normal(n).cumsum() / np.sqrt(n)
    dvol = pd.Series(np.clip(dvol, 20, 150), index=idx, name="dvol_close")
    return df, dvol


def test_iv_multiplier_tilt_mode_is_all_ones():
    # In non-derisk modes the exposure multiplier is the identity (1.0) — the
    # tilt is applied additively by iv_direction_tilt, not here.
    df, dvol = _series()
    m = iv_multiplier(dvol, df.index, mode="tilt")
    assert (m == 1.0).all()
    assert len(m) == len(df)


def test_net_returns_iv_derisk_path_computes_finite_series():
    # mode!='none' exercises the actual IV-adjusted net-return computation
    # (position × fwd-return − costs − funding), not the baseline passthrough.
    df, dvol = _series()
    r = tsmom_net_returns_iv(
        df, dvol, P, mode="derisk", fee_bps=5.5, slippage_bps=5.0, funding_bps=1.0
    )
    assert len(r) == len(df)
    assert np.isfinite(r).all()


def test_net_returns_iv_derisk_differs_from_none_baseline():
    # With a sustained DVOL spike the de-risk overlay must shrink exposure, so
    # the overlay net returns differ from the mode='none' baseline.
    df, dvol = _series()
    dvol.iloc[-500:] = 200.0  # spike → strong de-risk on the tail
    base = tsmom_net_returns_iv(df, dvol, P, mode="none")
    der = tsmom_net_returns_iv(df, dvol, P, mode="derisk", strength=0.5)
    assert not der.equals(base)


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__, "-v"]))
