"""
Cross-Sectional Momentum (XSMOM) — Jegadeesh & Titman (1993).

The dollar-neutral complement to TSMOM (`strategy/tsmom.py`). Where TSMOM bets on
each asset's *own* trailing-return sign independently, XSMOM *ranks* the assets
against each other each rebalance and goes **long the top-N momentum names, short
the bottom-N**, equal weight within each leg. The book is market-neutral (gross
~2x, net ~0), so it harvests cross-sectional dispersion rather than market beta —
a different risk profile that can pay even in flat or falling markets.

This directly reuses the lessons from the TSMOM study:
  * a LONG ranking lookback (short lookbacks churn and die to costs),
  * a daily REBALANCE throttle (hourly re-ranking churns turnover for noise),
  * funding charged on held notional (a near-always-in book pays it),
  * judged by the same significance machinery (`analysis.significance`).

Signal at bar t (decided at the close of t, applied to the t->t+1 return — so the
backtest is causal / leak-free):
    score_i  = close_i[t] / close_i[t-lookback] - 1        (trailing return)
    long  the n_long highest scores  (+1/n_long each)
    short the n_short lowest  scores  (-1/n_short each)
    others flat.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class XsmomParams:
    """Configuration for the cross-sectional momentum strategy.

    Ranks the universe by trailing return each rebalance and holds the top
    ``n_long`` names long / bottom ``n_short`` short. (Refuted on crypto — just
    beta, no selection edge; see results/XSMOM_FINDINGS.md.)

    Attributes:
        lookback: Ranking window in bars (720h = 30d on 1h).
        n_long: Number of top-momentum names to hold long.
        n_short: Number of bottom-momentum names to short.
        rebalance: Bars between re-ranks (24 = daily on 1h).
        bars_per_year: Bars per year, for annualising vol (1h → 24*365).
    """
    lookback: int = 720          # ranking window (bars). 720h = 30d on 1h.
    n_long: int = 3              # number of top-momentum names to hold long.
    n_short: int = 3             # number of bottom-momentum names to short.
    rebalance: int = 24          # bars between re-ranks (24 = daily on 1h).
    bars_per_year: int = 24 * 365


def xsmom_weights(data: dict, params: XsmomParams | None = None) -> pd.DataFrame:
    """
    Target weight per asset over time — a DataFrame indexed by the common bar
    index, columns = symbols, values = signed weight (long +1/n_long, short
    -1/n_short, else 0). Dollar-neutral each active bar.

    Weights are decided at the close of bar t (using returns through t) and a
    leak-free backtest applies them to the t->t+1 return. Between rebalance bars
    the weights are held (forward-filled from the last rebalance bar).
    """
    p = params or XsmomParams()
    closes = pd.DataFrame({s: df["close"].astype(float) for s, df in data.items()})
    closes = closes.dropna(how="any")  # align on the common index

    score = closes / closes.shift(p.lookback) - 1.0
    n_assets = closes.shape[1]
    n_long = min(p.n_long, n_assets)
    n_short = min(p.n_short, n_assets - n_long) if n_assets > n_long else 0

    # Vectorised ranking: rank ascending so the highest momentum gets rank
    # n_assets. Winners are the top n_long ranks; losers the bottom n_short.
    ranks = score.rank(axis=1, method="first", ascending=True)
    valid = ranks.notna().all(axis=1)  # warmup rows (any NaN score) → flat
    long_mask = ranks.gt(n_assets - n_long)
    short_mask = ranks.le(n_short)
    weights = (long_mask.astype(float) * (1.0 / n_long if n_long else 0.0)
               - short_mask.astype(float) * (1.0 / n_short if n_short else 0.0))
    weights = weights.where(valid, other=0.0)

    # Rebalance throttle: only update weights every `rebalance`-th bar; hold in
    # between (causal forward-fill). Mirrors TsmomParams.rebalance.
    if p.rebalance > 1:
        grid = (np.arange(len(weights)) % p.rebalance) == 0
        weights = weights.where(pd.Series(grid, index=weights.index), other=np.nan)
        weights = weights.ffill().fillna(0.0)

    return weights


def xsmom_net_returns(data: dict, params: XsmomParams | None = None,
                      fee_bps: float = 5.5, slippage_bps: float = 5.0,
                      funding_bps: float = 0.0) -> pd.Series:
    """
    Per-bar net return of the dollar-neutral XSMOM book (gross - costs), indexed
    by the common bar index. Each asset's weight earns its own t->t+1 return;
    transaction cost is charged on per-asset turnover and (optionally) funding on
    each asset's |weight| at every 8h settlement.
    """
    p = params or XsmomParams()
    w = xsmom_weights(data, p)
    closes = pd.DataFrame({s: df["close"].astype(float) for s, df in data.items()})
    closes = closes.reindex(w.index)
    fwd = closes.shift(-1) / closes - 1.0

    gross = (w * fwd).sum(axis=1)
    cost_rate = (fee_bps + slippage_bps) / 10_000.0
    turnover = w.diff().abs().fillna(w.abs()).sum(axis=1)
    costs = turnover * cost_rate

    idx = w.index
    if funding_bps and isinstance(idx, pd.DatetimeIndex):
        settle = (idx.minute == 0) & idx.hour.isin((0, 8, 16))
        funding = w.abs().sum(axis=1) * np.where(settle, funding_bps / 10_000.0, 0.0)
    else:
        funding = 0.0

    return (gross - costs - funding).fillna(0.0)


def backtest_xsmom(data: dict, params: XsmomParams | None = None,
                   fee_bps: float = 5.5, slippage_bps: float = 5.0,
                   funding_bps: float = 0.0, initial_equity: float = 10_000.0) -> dict:
    """Vectorised, leak-free XSMOM backtest. Returns a metrics dict + equity."""
    p = params or XsmomParams()
    net = xsmom_net_returns(data, p, fee_bps, slippage_bps, funding_bps)
    equity = initial_equity * (1.0 + net).cumprod()
    ann = p.bars_per_year

    active = net[net != 0]
    mean = active.mean() if len(active) else 0.0
    std = active.std(ddof=0) if len(active) else 0.0
    sharpe = (mean / std * np.sqrt(ann)) if std > 0 else 0.0
    downside = active[active < 0].std(ddof=0) if len(active) else 0.0
    sortino = (mean / downside * np.sqrt(ann)) if downside > 0 else 0.0

    roll_max = equity.cummax()
    max_dd = float(((equity - roll_max) / roll_max).min()) if len(equity) else 0.0
    total_return = float(equity.iloc[-1] / initial_equity - 1.0) if len(equity) else 0.0
    n_bars = int((net != 0).sum())
    years = max(n_bars / ann, 1e-9)
    cagr = (1.0 + total_return) ** (1.0 / years) - 1.0 if total_return > -1 else -1.0

    w = xsmom_weights(data, p)
    turnover = w.diff().abs().fillna(w.abs()).sum(axis=1)

    return {
        "total_return": total_return,
        "cagr": cagr,
        "sharpe": float(sharpe),
        "sortino": float(sortino),
        "max_drawdown": max_dd,
        "calmar": float(cagr / abs(max_dd)) if max_dd < 0 else 0.0,
        "n_assets": w.shape[1],
        "bars_in_market": n_bars,
        "total_bars": len(net),
        "avg_turnover": float(turnover.mean()),
        "final_equity": float(equity.iloc[-1]) if len(equity) else initial_equity,
        "equity_curve": equity,
        "net_returns": net,
    }
