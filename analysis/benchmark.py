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

import numpy as np

from backtest.engine import run_backtest
from data.synthetic import MAX_SYNTHETIC_DAYS, _days, make_gbm_series, make_realistic_series

# Back-compat alias: the original benchmark used regime-switching GBM.
make_price_series = make_gbm_series

_GENERATORS = {"gbm": make_gbm_series, "realistic": make_realistic_series}
MAX_BENCHMARK_SEEDS = 100


def _seeds(values):
    if isinstance(values, (str, bytes)):
        raise ValueError("seeds must be a non-empty iterable of integers")
    try:
        normalized = tuple(values)
    except TypeError as exc:
        raise ValueError("seeds must be a non-empty iterable of integers") from exc
    if not 1 <= len(normalized) <= MAX_BENCHMARK_SEEDS:
        raise ValueError(f"seeds must contain between 1 and {MAX_BENCHMARK_SEEDS} values")
    if any(isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0
           for value in normalized):
        raise ValueError("seeds must be a non-empty iterable of non-negative integers")
    return tuple(int(value) for value in normalized)


def _bounded_count(label, maximum):
    def parse(value):
        try:
            normalized = int(value)
        except (TypeError, ValueError) as exc:
            raise argparse.ArgumentTypeError(f"{label} must be an integer") from exc
        if not 1 <= normalized <= maximum:
            raise argparse.ArgumentTypeError(f"{label} must be between 1 and {maximum}")
        return normalized
    return parse


def _num(metric_str) -> float:
    """Parse a metric value that may be a formatted string ('2.78%', '6.09')."""
    if isinstance(metric_str, (int, float)):
        return float(metric_str)
    return float(str(metric_str).replace("%", "").replace("∞", "inf"))


def benchmark(seeds=range(40, 45), days: int = 365, params=None, risk_params=None,
              fee_bps: float | None = None, funding_bps: float | None = None,
              generator: str = "gbm", verbose: bool = True) -> dict:
    """Run the engine across several seeds and return aggregate stats.

    generator : "gbm" (i.i.d. regime GBM) or "realistic" (vol-clustering +
                momentum/mean-reversion — a fairer test of strategy logic).
    """
    seeds = _seeds(seeds)
    days = _days(days)
    if generator not in _GENERATORS:
        raise ValueError(f"unsupported generator: {generator}")
    gen = _GENERATORS[generator]
    rows = []
    for s in seeds:
        df = gen(days=days, seed=s)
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
            "sharpeD":  _num(m.get("sharpe_daily", 0)),
            "return":   _num(m["total_return"]),
            "maxDD":    _num(m["max_drawdown"]),
            "win":      _num(m["win_rate"]),
            "trades":   m["n_trades"],
            "fees":     total_fees,
        })

    if not rows:
        return {"error": "no trades on any seed"}

    agg = {
        "sharpe":  float(np.mean([r["sharpe"]  for r in rows])),
        "sharpeD": float(np.mean([r["sharpeD"] for r in rows])),
        "return":  float(np.mean([r["return"]  for r in rows])),
        "maxDD":   float(np.mean([r["maxDD"]   for r in rows])),
        "win":     float(np.mean([r["win"]     for r in rows])),
        "trades":  float(np.mean([r["trades"]  for r in rows])),
        "fees":    float(np.mean([r["fees"]    for r in rows])),
        "rows":    rows,
    }
    if verbose:
        print(f"\n{'seed':>6} {'sharpe':>8} {'sharpeD':>8} {'return%':>9} {'maxDD%':>8} {'win%':>7} {'trades':>7}")
        for r in rows:
            print(f"{r['seed']:>6} {r['sharpe']:>8.2f} {r['sharpeD']:>8.2f} {r['return']:>9.2f} "
                  f"{r['maxDD']:>8.2f} {r['win']:>7.1f} {r['trades']:>7}")
        print(f"{'MEAN':>6} {agg['sharpe']:>8.2f} {agg['sharpeD']:>8.2f} {agg['return']:>9.2f} "
              f"{agg['maxDD']:>8.2f} {agg['win']:>7.1f} {agg['trades']:>7.1f}")
    return agg


def report_card(params=None, seeds=range(40, 50), days: int = 365) -> dict:
    """One-shot honest strategy assessment: both generators × (no-cost vs costed).

    Surfaces the two findings that matter most — (1) how much of the edge is
    consumed by realistic costs, and (2) whether the strategy actually exploits
    momentum (realistic) vs merely surviving a random walk (gbm).
    """
    seeds = _seeds(seeds)
    days = _days(days)
    rows = {}
    print("\n" + "=" * 72)
    print("  STRATEGY REPORT CARD  (mean over "
          f"{len(seeds)} seeds, {days}d; sharpe_daily / return / maxDD)")
    print("=" * 72)
    print(f"  {'scenario':<26}{'sharpeD':>9}{'return%':>9}{'maxDD%':>9}{'trades':>8}")
    for gen in ("gbm", "realistic"):
        for label, fee, fund in (("no-cost", 0.0, 0.0), ("realistic-cost", None, None)):
            a = benchmark(seeds=seeds, days=days, params=params, generator=gen,
                          fee_bps=fee, funding_bps=fund, verbose=False)
            key = f"{gen}/{label}"
            rows[key] = a
            if "error" in a:
                print(f"  {key:<26}{'— no trades —':>35}")
                continue
            print(f"  {key:<26}{a['sharpeD']:>9.2f}{a['return']:>9.2f}"
                  f"{a['maxDD']:>9.2f}{a['trades']:>8.0f}")
    # Cost drag callouts
    for gen in ("gbm", "realistic"):
        nc, rc = rows.get(f"{gen}/no-cost"), rows.get(f"{gen}/realistic-cost")
        if nc and rc and "error" not in nc and "error" not in rc:
            print(f"  → {gen}: costs cut return by "
                  f"{nc['return'] - rc['return']:.2f}pp")
    print("=" * 72)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=_bounded_count("seeds", MAX_BENCHMARK_SEEDS), default=5)
    ap.add_argument("--days", type=_bounded_count("days", MAX_SYNTHETIC_DAYS), default=365)
    ap.add_argument("--fee-bps", type=float, default=None)
    ap.add_argument("--generator", choices=["gbm", "realistic"], default="gbm")
    ap.add_argument("--report", action="store_true",
                    help="full report card: both generators × cost on/off")
    args = ap.parse_args()
    if args.report:
        report_card(seeds=range(40, 40 + args.seeds), days=args.days)
    else:
        benchmark(seeds=range(40, 40 + args.seeds), days=args.days,
                  fee_bps=args.fee_bps, generator=args.generator)
