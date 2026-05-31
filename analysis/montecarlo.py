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

import numpy as np


def bootstrap(result, n_sims: int = 1000, seed: int = 0,
              initial_equity: float | None = None,
              dd_thresholds=(0.10, 0.20),
              return_samples: bool = False) -> dict:
    """
    Bootstrap *result*'s trades into n_sims equity paths.

    Each simulation draws a resample (with replacement) of the realised trades
    and rebuilds an equity path from their net PnL, yielding the distribution of
    three outcomes: total return, max drawdown, and the annualised (per-trade)
    Sharpe ratio. Returns percentiles / probabilities of those distributions.

    If *return_samples* is True, the raw per-sim arrays are attached under the
    ``"samples"`` key (for plotting). They are omitted by default so the returned
    dict stays cheaply comparable/serialisable.
    """
    trades = result.trades
    if not trades:
        return {"error": "no trades to bootstrap"}

    pnls = np.array([t.net_pnl for t in trades], dtype=float)
    # Net per-trade return as a fraction of leg notional — the unit for Sharpe.
    rets = np.array(
        [t.net_pnl / (t.entry_price * t.size) if t.entry_price * t.size else 0.0
         for t in trades],
        dtype=float,
    )
    init = initial_equity if initial_equity is not None else float(result.equity_curve.iloc[0])
    if init <= 0:
        return {"error": "non-positive initial equity"}

    # Annualisation factor for the per-trade Sharpe — trades per year from the
    # backtest's calendar span (mirrors BacktestResult.metrics()).
    span_days = (result.equity_curve.index[-1] - result.equity_curve.index[0]).days
    years = max(span_days / 365.0, 0.01)
    ann_factor = np.sqrt(len(trades) / years)

    rng = np.random.default_rng(seed)
    n   = len(pnls)

    final_returns = np.empty(n_sims)
    max_dds       = np.empty(n_sims)
    sharpes       = np.empty(n_sims)
    for k in range(n_sims):
        idx        = rng.integers(0, n, size=n)   # shared resample for all stats
        sample_pnl = pnls[idx]
        sample_ret = rets[idx]
        eq         = init + np.concatenate([[0.0], np.cumsum(sample_pnl)])
        peak       = np.maximum.accumulate(eq)
        max_dds[k]       = ((eq - peak) / peak).min()
        final_returns[k] = (eq[-1] - init) / init
        sd               = sample_ret.std()
        sharpes[k]       = (sample_ret.mean() / sd * ann_factor) if sd > 0 else 0.0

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
        "sharpe_p5":     pct(sharpes, 5),
        "sharpe_median": pct(sharpes, 50),
        "sharpe_p95":    pct(sharpes, 95),
        "prob_loss":     float((final_returns < 0).mean()),
    }
    for thr in dd_thresholds:
        out[f"prob_dd_gt_{int(thr*100)}pct"] = float((max_dds < -thr).mean())
    if return_samples:
        out["samples"] = {
            "returns":  final_returns,
            "max_dds":  max_dds,
            "sharpes":  sharpes,
        }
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
        f"  Sharpe   5/50/95 : {stats['sharpe_p5']:.2f} / "
        f"{stats['sharpe_median']:.2f} / {stats['sharpe_p95']:.2f}",
        f"  P(loss)          : {stats['prob_loss']:.1%}",
    ]
    for k, v in stats.items():
        if k.startswith("prob_dd_gt_"):
            thr = k.replace("prob_dd_gt_", "").replace("pct", "")
            lines.append(f"  P(maxDD > {thr}%)     : {v:.1%}")
    return "\n".join(lines)
