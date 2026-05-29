"""
Multi-seed benchmark harness running the *real* backtest engine
(backtest/engine.py) over regime-switching synthetic GBM data.

This is the canonical way to measure the profitability/risk impact of an
engine change: it exercises the same code path as live trading (indicators →
signals → engine), unlike the standalone loops in run_dryrun*.py.

Usage:
    python -m analysis.benchmark [--seeds 5] [--days 365]
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from backtest.engine import run_backtest


def make_price_series(days: int = 365, start_price: float = 95_000, seed: int = 7) -> pd.DataFrame:
    """Regime-switching hourly OHLCV that mirrors BTC behaviour (shared with run_dryrun)."""
    n   = days * 24
    rng = np.random.default_rng(seed)

    regimes = []
    i = 0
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
    cr     = np.abs(rng.normal(0, 0.006, n))
    highs  = prices * (1 + cr)
    lows   = prices * (1 - cr)
    opens  = np.roll(prices, 1); opens[0] = prices[0]
    volume = rng.lognormal(12, 0.5, n) * 200

    idx = pd.date_range(
        end=datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0),
        periods=n, freq="1h"
    )
    return pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": prices, "volume": volume},
        index=idx,
    )


def _num(metric_str) -> float:
    """Parse a metric value that may be a formatted string ('2.78%', '6.09')."""
    if isinstance(metric_str, (int, float)):
        return float(metric_str)
    return float(str(metric_str).replace("%", "").replace("∞", "inf"))


def benchmark(seeds=range(40, 45), days: int = 365, params=None, risk_params=None,
              fee_bps: float | None = None, funding_bps: float | None = None,
              verbose: bool = True) -> dict:
    """Run the engine across several seeds and return aggregate stats."""
    rows = []
    for s in seeds:
        df = make_price_series(days=days, seed=s)
        kwargs = {}
        if fee_bps is not None:
            kwargs["fee_bps"] = fee_bps
        if funding_bps is not None:
            kwargs["funding_bps"] = funding_bps
        result = run_backtest(df, "BTC/USDT:USDT", params=params, risk_params=risk_params, **kwargs)
        m = result.metrics()
        if "error" in m:
            continue
        total_fees = sum(getattr(t, "fee", 0.0) for t in result.trades)
        rows.append({
            "seed":     s,
            "sharpe":   _num(m["sharpe"]),
            "return":   _num(m["total_return"]),
            "maxDD":    _num(m["max_drawdown"]),
            "win":      _num(m["win_rate"]),
            "trades":   m["n_trades"],
            "fees":     total_fees,
        })

    if not rows:
        return {"error": "no trades on any seed"}

    agg = {
        "sharpe": float(np.mean([r["sharpe"] for r in rows])),
        "return": float(np.mean([r["return"] for r in rows])),
        "maxDD":  float(np.mean([r["maxDD"]  for r in rows])),
        "win":    float(np.mean([r["win"]    for r in rows])),
        "trades": float(np.mean([r["trades"] for r in rows])),
        "fees":   float(np.mean([r["fees"]   for r in rows])),
        "rows":   rows,
    }
    if verbose:
        print(f"\n{'seed':>6} {'sharpe':>8} {'return%':>9} {'maxDD%':>8} {'win%':>7} {'trades':>7} {'fees$':>9}")
        for r in rows:
            print(f"{r['seed']:>6} {r['sharpe']:>8.2f} {r['return']:>9.2f} "
                  f"{r['maxDD']:>8.2f} {r['win']:>7.1f} {r['trades']:>7} {r['fees']:>9.2f}")
        print(f"{'MEAN':>6} {agg['sharpe']:>8.2f} {agg['return']:>9.2f} "
              f"{agg['maxDD']:>8.2f} {agg['win']:>7.1f} {agg['trades']:>7.1f} {agg['fees']:>9.2f}")
    return agg


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--days", type=int, default=365)
    ap.add_argument("--fee-bps", type=float, default=None)
    args = ap.parse_args()
    benchmark(seeds=range(40, 40 + args.seeds), days=args.days, fee_bps=args.fee_bps)
