"""
Monte-Carlo bootstrap of the trade sequence.

A single backtest is one realised ordering of trades. Resampling the
per-trade net PnL (with replacement) into many synthetic equity paths reveals
the *distribution* of outcomes — confidence bands on return and max drawdown,
and tail probabilities (chance of a loss, chance of breaching a DD threshold).
This guards against over-trusting a single lucky/unlucky sequence.

PnL is treated as dollar-additive on the starting equity (no compounding),
which is appropriate for the engine's fixed-fractional sizing and small
per-trade returns.
"""
from __future__ import annotations

import argparse
import math
import numpy as np

MAX_SIMULATIONS = 100_000


def simulation_count_arg(value: str) -> int:
    """Argparse adapter for bounded Monte Carlo workloads (0 disables)."""
    try:
        parsed = int(value)
    except ValueError as e:
        raise argparse.ArgumentTypeError("mc must be an integer") from e
    if not 0 <= parsed <= MAX_SIMULATIONS:
        raise argparse.ArgumentTypeError(
            f"mc must be between 0 and {MAX_SIMULATIONS}")
    return parsed


def bootstrap(result, n_sims: int = 1000, seed: int = 0,
              initial_equity: float | None = None,
              dd_thresholds=(0.10, 0.20)) -> dict:
    """
    Bootstrap *result*'s trades into n_sims equity paths.

    Returns a dict of distribution statistics: percentiles of total return and
    max drawdown, probability of an overall loss, and probability of breaching
    each drawdown threshold in dd_thresholds.
    """
    if not isinstance(n_sims, int) or isinstance(n_sims, bool) \
            or not 1 <= n_sims <= MAX_SIMULATIONS:
        raise ValueError(f"n_sims must be between 1 and {MAX_SIMULATIONS}")
    if any(not isinstance(thr, (int, float)) or isinstance(thr, bool)
           or not math.isfinite(thr) or not 0 < thr <= 1 for thr in dd_thresholds):
        raise ValueError("dd_thresholds must contain only finite values in (0, 1]")
    trades = result.trades
    if not trades:
        return {"error": "no trades to bootstrap"}

    pnls = np.array([t.net_pnl for t in trades], dtype=float)
    if not np.isfinite(pnls).all():
        raise ValueError("trade PnL values must be finite")
    init = initial_equity if initial_equity is not None else float(result.equity_curve.iloc[0])
    if not isinstance(init, (int, float)) or isinstance(init, bool) \
            or not math.isfinite(init) or init <= 0:
        return {"error": "non-positive initial equity"}

    rng = np.random.default_rng(seed)
    n   = len(pnls)

    final_returns = np.empty(n_sims)
    max_dds       = np.empty(n_sims)
    for k in range(n_sims):
        sample = rng.choice(pnls, size=n, replace=True)
        eq     = init + np.concatenate([[0.0], np.cumsum(sample)])
        peak   = np.maximum.accumulate(eq)
        max_dds[k]       = ((eq - peak) / peak).min()
        final_returns[k] = (eq[-1] - init) / init

    def pct(a, q):
        return float(np.percentile(a, q))

    out = {
        "n_sims":        n_sims,
        "n_trades":      n,
        "return_p5":     pct(final_returns, 5),
        "return_median": pct(final_returns, 50),
        "return_p95":    pct(final_returns, 95),
        "return_mean":   float(final_returns.mean()),
        "maxdd_median":  pct(max_dds, 50),
        "maxdd_p95":     pct(max_dds, 5),    # 5th pct of a negative dist = worst-tail DD
        "prob_loss":     float((final_returns < 0).mean()),
    }
    for thr in dd_thresholds:
        out[f"prob_dd_gt_{int(thr*100)}pct"] = float((max_dds < -thr).mean())
    return out


def format_report(stats: dict) -> str:
    """Human-readable one-block summary of bootstrap() output."""
    if "error" in stats:
        return f"Monte Carlo: {stats['error']}"
    lines = [
        f"Monte Carlo bootstrap ({stats['n_sims']} sims, {stats['n_trades']} trades)",
        f"  Return   5/50/95 : {stats['return_p5']:+.2%} / "
        f"{stats['return_median']:+.2%} / {stats['return_p95']:+.2%}",
        f"  Max DD   med/worst: {stats['maxdd_median']:.2%} / {stats['maxdd_p95']:.2%}",
        f"  P(loss)          : {stats['prob_loss']:.1%}",
    ]
    for k, v in stats.items():
        if k.startswith("prob_dd_gt_"):
            thr = k.replace("prob_dd_gt_", "").replace("pct", "")
            lines.append(f"  P(maxDD > {thr}%)     : {v:.1%}")
    return "\n".join(lines)
