"""Shared research harness: load real data, build validated TSMOM book, OOS split.

Reused by all research_* studies. The validated deployable TSMOM config is
lookback=720, vol_window=336, target_vol=0.20, max_leverage=1.0, rebalance=24
(daily) on the BTC/ETH/SOL 1h book — see config/settings.py.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from data.csv_loader import load_multiple_csv  # noqa: E402
from strategy.tsmom import TsmomParams, tsmom_signals, tsmom_net_returns, realised_vol  # noqa: E402
from analysis import significance as sig  # noqa: E402

SYMBOLS = ["BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT"]
BARS_PER_YEAR = 24 * 365
OOS_MONTHS = 6  # last 6 months held out


def validated_params() -> TsmomParams:
    return TsmomParams(lookback=720, vol_window=336, target_vol=0.20,
                       max_leverage=1.0, rebalance=24, bars_per_year=BARS_PER_YEAR)


def load_data(directory: str | Path = None, balanced: bool = True) -> dict[str, pd.DataFrame]:
    """Load BTC/ETH/SOL 1h. ``balanced`` (default) clips every asset to the
    overlapping date range so the pooled book is a consistent 3-asset panel —
    the cache can hold uneven histories (e.g. BTC back to 2018 but ETH/SOL only
    to 2021), which would otherwise make the equal-weight pool BTC-only for the
    pre-2021 stretch and silently change the baseline Sharpe.
    """
    data = load_multiple_csv(directory or ROOT / "data" / "cache", SYMBOLS, "1h")
    if balanced and data:
        start = max(df.index.min() for df in data.values())
        end = min(df.index.max() for df in data.values())
        data = {s: df.loc[start:end] for s, df in data.items()}
    return data


def oos_cutoff(index: pd.DatetimeIndex) -> pd.Timestamp:
    """Timestamp splitting IS (before) from OOS (>= cutoff) = last OOS_MONTHS."""
    return index.max() - pd.DateOffset(months=OOS_MONTHS)


def ann_sharpe(returns) -> float:
    return sig.annualised_sharpe(returns, BARS_PER_YEAR)


def book_net_returns(data: dict, params: TsmomParams = None) -> dict[str, pd.Series]:
    """Per-asset TSMOM net return series."""
    p = params or validated_params()
    return {s: tsmom_net_returns(df, p) for s, df in data.items()}


def pooled_returns(data: dict, params: TsmomParams = None) -> pd.Series:
    """Equal-weight average of the per-asset net returns (the deployed book)."""
    rets = book_net_returns(data, params)
    mat = pd.DataFrame(rets)
    return mat.mean(axis=1)
