"""
Synthetic OHLCV generators for backtest stress-testing.

Two generators:
  - make_gbm_series:        regime-switching GBM with i.i.d. within-regime
                            returns (a near-random walk — useful for measuring
                            cost drag, but a trend strategy can't have edge on it).
  - make_realistic_series:  adds the stylised facts of real crypto that actually
                            give a directional strategy something to capture:
                              * volatility clustering (GARCH(1,1)-style)
                              * return autocorrelation — momentum inside trends,
                                mean-reversion inside chop
                              * fat tails (Student-t innovations)
                            ATR-style intrabar range scales with current vol.

Both return a DataFrame indexed by a tz-aware UTC hourly DatetimeIndex with
columns [open, high, low, close, volume] — the engine's canonical shape.
"""
from __future__ import annotations
from datetime import datetime, timezone

import numpy as np
import pandas as pd


def _hourly_index(n: int) -> pd.DatetimeIndex:
    return pd.date_range(
        end=datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0),
        periods=n, freq="1h",
    )


def _ohlc_from_close(prices, sigma, rng, vol_scale=0.6):
    """Build O/H/L/V around a close path; intrabar range tracks local vol."""
    n = len(prices)
    cr     = np.abs(rng.normal(0, 1, n)) * sigma * vol_scale
    highs  = prices * (1 + cr)
    lows   = prices * (1 - cr)
    opens  = np.roll(prices, 1); opens[0] = prices[0]
    # Volume rises with volatility (realistic) + lognormal noise
    volume = rng.lognormal(12, 0.5, n) * 200 * (1 + 5 * sigma)
    return opens, highs, lows, volume


def make_gbm_series(days: int = 365, start_price: float = 95_000, seed: int = 7) -> pd.DataFrame:
    """Regime-switching GBM (i.i.d. within regime). Matches the original bench."""
    n   = days * 24
    rng = np.random.default_rng(seed)

    regimes, i = [], 0
    while i < n:
        mode   = rng.choice(["bull", "bear", "chop"], p=[0.40, 0.20, 0.40])
        length = int(rng.uniform(100, 400))
        regimes.extend([mode] * min(length, n - i))
        i += min(length, n - i)

    mu_m  = {"bull": 0.0006,  "bear": -0.0004, "chop": 0.0001}
    sig_m = {"bull": 0.007,   "bear": 0.009,   "chop": 0.005}

    log_ret = np.array([
        (mu_m[r] - 0.5 * sig_m[r] ** 2) + sig_m[r] * rng.normal()
        for r in regimes
    ])
    prices = np.clip(start_price * np.exp(np.cumsum(log_ret)), 1, None)
    sigma  = np.array([sig_m[r] for r in regimes])
    opens, highs, lows, volume = _ohlc_from_close(prices, sigma, rng)
    return pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": prices, "volume": volume},
        index=_hourly_index(n),
    )


def make_realistic_series(days: int = 365, start_price: float = 95_000, seed: int = 7,
                          momentum: float = 0.08, reversion: float = -0.10,
                          df_t: float = 4.0) -> pd.DataFrame:
    """
    Regime-switching series with volatility clustering, return autocorrelation,
    and fat tails — a fairer test bed for a directional strategy.

    momentum  : AR(1) coefficient on de-meaned returns inside bull/bear trends
                (>0 → trends persist, which trend-following can exploit).
    reversion : AR(1) coefficient inside chop (<0 → whipsaw / mean-revert).
    df_t      : Student-t degrees of freedom for innovations (lower → fatter tails).
    """
    n   = days * 24
    rng = np.random.default_rng(seed)

    # 1. Regime path
    regimes, i = [], 0
    while i < n:
        mode   = rng.choice(["bull", "bear", "chop"], p=[0.40, 0.20, 0.40])
        length = int(rng.uniform(100, 400))
        regimes.extend([mode] * min(length, n - i))
        i += min(length, n - i)
    regimes = regimes[:n]

    mu_m  = {"bull": 0.0006,  "bear": -0.0004, "chop": 0.0001}
    base_sig = {"bull": 0.007, "bear": 0.009, "chop": 0.005}
    phi_m = {"bull": momentum, "bear": momentum, "chop": reversion}

    # 2. GARCH(1,1) volatility around the regime's base level
    omega, alpha, beta = 0.05, 0.10, 0.85   # persistent vol clustering
    sigma2 = np.empty(n)
    eps    = np.empty(n)
    sigma2[0] = base_sig[regimes[0]] ** 2
    # Student-t innovations, normalised to unit variance
    t_scale = np.sqrt(df_t / (df_t - 2))
    z = rng.standard_t(df_t, n) / t_scale

    log_ret = np.empty(n)
    prev_demeaned = 0.0
    for k in range(n):
        r = regimes[k]
        base2 = base_sig[r] ** 2
        if k > 0:
            # GARCH recursion blended toward the regime base variance
            sigma2[k] = (1 - alpha - beta) * base2 + alpha * eps[k-1] ** 2 + beta * sigma2[k-1]
        sig = np.sqrt(max(sigma2[k], 1e-8))
        eps[k] = sig * z[k]
        mu = mu_m[r]
        # AR(1) on de-meaned returns → momentum or reversion
        demeaned = phi_m[r] * prev_demeaned + eps[k]
        log_ret[k] = (mu - 0.5 * sig ** 2) + demeaned
        prev_demeaned = demeaned

    prices = np.clip(start_price * np.exp(np.cumsum(log_ret)), 1, None)
    sigma  = np.sqrt(sigma2)
    opens, highs, lows, volume = _ohlc_from_close(prices, sigma, rng)
    return pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": prices, "volume": volume},
        index=_hourly_index(n),
    )
