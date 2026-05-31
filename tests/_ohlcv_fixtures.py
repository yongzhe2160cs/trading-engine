"""Self-contained OHLCV fixture builder for the data-pipeline tests.

Deliberately does NOT depend on data.synthetic so these tests are insulated from
changes to that helper's signature. Produces a clean canonical frame: hourly UTC
``DatetimeIndex`` named ``timestamp``, strictly positive OHLCV, valid OHLC
ordering (high is the bar max, low the bar min), no gaps, no NaN.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def make_ohlcv(n: int = 100, *, start: str = "2022-01-01", seed: int = 0) -> pd.DataFrame:
    """Build a clean hourly OHLCV frame of ``n`` bars."""
    rng = np.random.default_rng(seed)
    # Pin nanosecond resolution: pandas' default date_range unit has varied
    # across versions, and downstream epoch-ms conversion assumes a known unit.
    idx = pd.date_range(start, periods=n, freq="h", tz="UTC").as_unit("ns")
    idx.name = "timestamp"
    rets = rng.normal(0.0, 0.01, n)
    close = 100.0 * np.exp(np.cumsum(rets))
    open_ = np.empty(n)
    open_[0] = 100.0
    open_[1:] = close[:-1]
    base_hi = np.maximum(open_, close)
    base_lo = np.minimum(open_, close)
    high = base_hi * (1.0 + np.abs(rng.normal(0.0, 0.002, n)))
    low = base_lo * (1.0 - np.abs(rng.normal(0.0, 0.002, n)))
    volume = rng.uniform(10.0, 1000.0, n)
    return pd.DataFrame(
        {
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        },
        index=idx,
    )
