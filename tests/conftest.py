"""
Shared fixtures for the trader test suite.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

# Ensure project root is on sys.path
sys.path.insert(0, str(Path(__file__).parent.parent))


# ── Price data factories ───────────────────────────────────────────────────────

def _make_ohlcv(n: int, start: float = 100.0, trend: float = 0.0,
                vol: float = 0.01, seed: int = 0) -> pd.DataFrame:
    """Create a simple OHLCV DataFrame with controllable trend/vol."""
    rng = np.random.default_rng(seed)
    log_ret = trend + vol * rng.standard_normal(n)
    close = start * np.exp(np.cumsum(log_ret))
    cr = np.abs(rng.normal(0, vol * 0.5, n))
    high = close * (1 + cr)
    low  = close * (1 - cr)
    open_ = np.roll(close, 1); open_[0] = close[0]
    volume = rng.lognormal(10, 0.5, n) * 100

    idx = pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=idx,
    )


@pytest.fixture
def flat_ohlcv():
    """500 bars with zero trend — no signals expected."""
    return _make_ohlcv(500, trend=0.0, vol=0.002, seed=1)


@pytest.fixture
def bull_ohlcv():
    """1000 bars with strong uptrend — long signals expected."""
    return _make_ohlcv(1000, trend=0.0008, vol=0.005, seed=2)


@pytest.fixture
def bear_ohlcv():
    """1000 bars with strong downtrend — short signals expected."""
    return _make_ohlcv(1000, trend=-0.0008, vol=0.005, seed=3)


@pytest.fixture
def known_ohlcv():
    """Deterministic 300-bar dataset used for exact-value assertions."""
    return _make_ohlcv(300, start=50_000.0, trend=0.0003, vol=0.004, seed=42)


@pytest.fixture
def default_params():
    from config.settings import StrategyParams
    return StrategyParams()


@pytest.fixture
def default_risk():
    from config.settings import RiskParams
    return RiskParams()
