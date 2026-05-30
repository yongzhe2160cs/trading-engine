"""
Portfolio aggregation across symbols.

Combines independently-capitalised single-symbol BacktestResults into a
portfolio view: a summed mark-to-market equity curve, portfolio-level metrics
(net of costs, since each leg already is), return-correlation matrix, and the
diversification benefit (portfolio drawdown vs the capital-weighted average of
the individual sleeve drawdowns).

This models an equal-capital "sleeve" allocation — each symbol trades its own
slice of capital with its own risk state — which is exactly what the
single-symbol engine simulates. A shared-capital, cross-symbol-risk-netting
portfolio (using RiskManager heat / correlation discount in lockstep) is a
separate, heavier construction and is intentionally out of scope here.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _max_drawdown(curve: pd.Series) -> float:
    peak = curve.cummax()
    return float(((curve - peak) / peak).min())


def combine_equity(results: dict, align: str = "outer") -> pd.Series:
    """Sum per-symbol mark-to-market equity curves onto a unified time index.

    Each curve is forward-filled across the union of timestamps (a flat sleeve
    holds its last equity between its own bars), then summed.
    """
    curves = []
    for r in results.values():
        c = r.equity_curve.copy()
        c = c[~c.index.duplicated(keep="last")].sort_index()
        curves.append(c)
    if not curves:
        raise ValueError("no results to combine")
    idx = curves[0].index
    for c in curves[1:]:
        idx = idx.union(c.index)
    aligned = [c.reindex(idx).ffill().bfill() for c in curves]
    total = aligned[0].copy()
    for c in aligned[1:]:
        total = total + c
    total.name = "portfolio_equity"
    return total


def portfolio_metrics(results: dict) -> dict:
    """Aggregate metrics for a basket of single-symbol BacktestResults."""
    results = {k: v for k, v in results.items() if v.trades}
    if not results:
        return {"error": "no trades in any symbol"}

    eq = combine_equity(results)
    init = eq.iloc[0]
    total_return = (eq.iloc[-1] - init) / init
    max_dd = _max_drawdown(eq)

    daily = eq.resample("1D").last().ffill()
    dret  = daily.pct_change().dropna()
    sharpe_daily = (dret.mean() / dret.std() * np.sqrt(365)
                    if len(dret) > 1 and dret.std() > 0 else 0.0)

    # Capital-weighted average of individual sleeve drawdowns (equal weight)
    indiv_dds = [_max_drawdown(r.equity_curve) for r in results.values()]
    avg_indiv_dd = float(np.mean(indiv_dds))
    # Diversification benefit: how much shallower the portfolio DD is than the
    # average sleeve DD. Both values are negative fractions, so a shallower
    # (less negative) portfolio DD gives a positive benefit.
    diversification = max_dd - avg_indiv_dd   # >0 → portfolio DD is shallower

    all_trades = [t for r in results.values() for t in r.trades]
    total_fees    = sum(t.fee for t in all_trades)
    total_funding = sum(t.funding for t in all_trades)
    n_wins = sum(1 for t in all_trades if t.net_pnl > 0)

    return {
        "symbols":        list(results.keys()),
        "total_return":   f"{total_return:.2%}",
        "max_drawdown":   f"{max_dd:.2%}",
        "sharpe_daily":   f"{sharpe_daily:.2f}",
        "n_trades":       len(all_trades),
        "win_rate":       f"{n_wins/len(all_trades):.1%}",
        "avg_sleeve_dd":  f"{avg_indiv_dd:.2%}",
        "diversification": f"{diversification:+.2%}",
        "total_fees":     f"{total_fees:.2f}",
        "total_funding":  f"{total_funding:.2f}",
        "final_equity":   f"{eq.iloc[-1]:.2f}",
    }


def return_correlation(results: dict) -> pd.DataFrame:
    """Daily-return correlation matrix across the sleeve equity curves."""
    cols = {}
    for sym, r in results.items():
        daily = r.equity_curve.resample("1D").last().ffill()
        cols[sym] = daily.pct_change()
    df = pd.DataFrame(cols).dropna(how="all")
    return df.corr()
