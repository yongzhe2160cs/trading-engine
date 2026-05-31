"""
Shared fixtures for the end-to-end suite.

The E2E tests exercise the full pipeline (data → signal → backtest → report →
deploy gate, and data → live signal → rebalance plan → paper fill) using *only*
deterministic, self-generated data. Nothing here touches the network, a real
exchange, or the gitignored ``data/cache`` dump — so the suite runs identically
on a laptop and in CI with no API keys. Every series is seeded, so two runs of
the same test produce bit-identical numbers (see ``test_consistency.py``).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# Ensure the project root is importable when pytest is invoked from anywhere.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tests.e2e.synth import TSMOM_MAJORS, make_ohlcv, write_ohlcv_csv  # noqa: E402


@pytest.fixture
def btc_uptrend():
    """A long, clean BTC-like uptrend — momentum should profit on it."""
    return make_ohlcv(2200, start=20_000.0, trend=0.0005, vol=0.007, seed=42)


@pytest.fixture
def majors_data():
    """Three correlated-but-distinct trending majors keyed by data-symbol."""
    return {
        sym: make_ohlcv(
            2200,
            start=20_000.0 + 1_000.0 * i,
            trend=0.0004 + 0.0001 * i,
            vol=0.007,
            seed=10 + i,
        )
        for i, sym in enumerate(TSMOM_MAJORS)
    }


@pytest.fixture
def seeded_cache(tmp_path, majors_data):
    """Write the three majors to a temp cache dir and return that path.

    Used to point the dashboard's ``TSMOM_CACHE`` at deterministic data so the
    API tests never depend on the gitignored real dump.
    """
    cache = tmp_path / "cache"
    for sym, df in majors_data.items():
        write_ohlcv_csv(df, cache / f"{sym}_1h.csv")
    return cache
