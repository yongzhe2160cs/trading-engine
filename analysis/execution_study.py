"""
analysis/execution_study.py — order-execution optimisation studies.

Quantifies how much of a strategy's gross edge is lost to execution and how much
is recoverable by trading smarter. Four studies, each a pure function (data in,
dict out) built on :mod:`backtest.execution`:

    1. limit_vs_market_tsmom — passive (maker) entry vs taker entry on the real
       TSMOM book, netting the maker rebate against missed-fill adverse selection.
    2. entry_timing          — open vs close vs VWAP as the fill reference, on
       real 1h OHLCV.
    3. twap_split_study      — TWAP child-order splitting for large clips: market-
       impact reduction vs timing (execution) risk.
    4. fee_tier_study        — Bybit VIP fee tiers by account size and the P&L swing.

The TSMOM book (``strategy.tsmom``) is the right testbed: it is vol-targeted and
near-always-in, so it churns real turnover every rebalance and execution cost is
first-order (unlike the ~1%-exposure EMA-cross book). ``run_full_study`` wires the
four together over one symbol; ``run_execution_study.py`` drives it over the real
BTC/ETH/SOL cache.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from backtest.execution import (
    BYBIT_FEE_TIERS,
    CostModel,
    bybit_fee_tier,
    twap_cost_bps,
)
from strategy.tsmom import TsmomParams, tsmom_signals


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _tsmom_components(df: pd.DataFrame, params: TsmomParams):
    """Return (position, forward_return, turnover, direction) for a TSMOM book —
    the pieces every cost regime shares. Position decided at close of t earns over
    t→t+1; turnover is |Δposition| each bar (first bar = cost to open)."""
    sig = tsmom_signals(df, params)
    close = df["close"].astype(float)
    fwd_ret = close.shift(-1) / close - 1.0
    pos = sig["position"]
    turnover = pos.diff().abs().fillna(pos.abs())
    return pos, fwd_ret, turnover, sig["direction"]


def _book_metrics(net: pd.Series, direction: pd.Series, params: TsmomParams,
                  initial_equity: float = 10_000.0) -> dict:
    """Sharpe / return / drawdown for a per-bar net-return series."""
    net = net.fillna(0.0)
    equity = initial_equity * (1.0 + net).cumprod()
    active = net[direction != 0]
    ann = params.bars_per_year
    mean = active.mean() if len(active) else 0.0
    std = active.std(ddof=0) if len(active) else 0.0
    sharpe = (mean / std * np.sqrt(ann)) if std > 0 else 0.0
    roll_max = equity.cummax()
    max_dd = float(((equity - roll_max) / roll_max).min()) if len(equity) else 0.0
    return {
        "total_return": float(equity.iloc[-1] / initial_equity - 1.0),
        "sharpe": float(sharpe),
        "max_drawdown": max_dd,
        "final_equity": float(equity.iloc[-1]),
    }


# ---------------------------------------------------------------------------
# Study 1 — limit (maker) vs market (taker) entry on the TSMOM book
# ---------------------------------------------------------------------------
def limit_vs_market_tsmom(df: pd.DataFrame, *,
                          params: Optional[TsmomParams] = None,
                          cost_model: Optional[CostModel] = None,
                          maker_fill_prob: float = 0.70,
                          initial_equity: float = 10_000.0) -> dict:
    """Compare market-order vs passive-limit execution of the same TSMOM path.

    Both regimes trade the identical position schedule; only the per-turnover cost
    differs. Market pays taker + slippage on every unit of turnover. Limit pays
    the *expected* passive cost: a maker fill (prob ``maker_fill_prob``, earning
    the rebate, no spread) blended with a taker chase on a miss (taker + slippage
    + adverse-fill penalty). The terminal-equity delta is the net execution edge.
    """
    p = params or TsmomParams()
    cm = cost_model or CostModel()
    pos, fwd_ret, turnover, direction = _tsmom_components(df, p)
    gross = pos * fwd_ret

    market_bps = cm.taker_cost_bps()
    limit_bps = cm.expected_limit_bps(fill_prob=maker_fill_prob)

    net_market = gross - turnover * (market_bps / 10_000.0)
    net_limit = gross - turnover * (limit_bps / 10_000.0)

    m_stats = _book_metrics(net_market, direction, p, initial_equity)
    l_stats = _book_metrics(net_limit, direction, p, initial_equity)

    total_turnover = float(turnover.sum())
    saving_frac = (market_bps - limit_bps) / 10_000.0 * total_turnover
    return {
        "maker_fill_prob": maker_fill_prob,
        "breakeven_fill_prob": cm.breakeven_fill_prob(),
        "market_cost_bps": market_bps,
        "limit_expected_cost_bps": limit_bps,
        "per_turnover_saving_bps": market_bps - limit_bps,
        "total_turnover": total_turnover,
        "cost_saving_fraction": saving_frac,
        "market": m_stats,
        "limit": l_stats,
        "return_uplift": l_stats["total_return"] - m_stats["total_return"],
        "sharpe_uplift": l_stats["sharpe"] - m_stats["sharpe"],
    }


def fill_prob_sweep(df: pd.DataFrame, *, params: Optional[TsmomParams] = None,
                    cost_model: Optional[CostModel] = None,
                    probs=(0.5, 0.6, 0.7, 0.8, 0.9, 1.0)) -> list:
    """Return-uplift of limit vs market across a range of assumed fill rates.

    The 70% assumption is one point; this shows how sensitive the conclusion is to
    it and where (relative to the breakeven fill prob) limit entry starts to pay.
    Each row: {fill_prob, limit_cost_bps, return_uplift, sharpe_uplift}.
    """
    cm = cost_model or CostModel()
    rows = []
    for q in probs:
        r = limit_vs_market_tsmom(df, params=params, cost_model=cm, maker_fill_prob=q)
        rows.append({
            "fill_prob": q,
            "limit_cost_bps": r["limit_expected_cost_bps"],
            "return_uplift": r["return_uplift"],
            "sharpe_uplift": r["sharpe_uplift"],
        })
    return rows


# ---------------------------------------------------------------------------
# Study 2 — entry timing: open vs close vs VWAP
# ---------------------------------------------------------------------------
def entry_timing(ohlcv: pd.DataFrame) -> dict:
    """Compare bar open / close / VWAP as the execution reference price.

    Uses real 1h OHLCV. VWAP is approximated bar-by-bar as the typical price
    (H+L+C)/3 — the standard intrabar VWAP proxy when tick data is unavailable.
    The headline is each reference's average gap vs the bar open, in bps: how much
    your average entry price shifts depending on *when* in the bar you execute.
    """
    o, h, l, c = ohlcv["open"], ohlcv["high"], ohlcv["low"], ohlcv["close"]
    vwap = (h + l + c) / 3.0
    base = o
    out = {}
    for name, series in {"open": o, "close": c, "vwap": vwap}.items():
        gap = ((series - base) / base * 1e4).replace([np.inf, -np.inf], np.nan).dropna()
        out[name] = {
            "mean_gap_vs_open_bps": float(gap.mean()),
            "std_gap_vs_open_bps": float(gap.std()),
            "mean_abs_gap_bps": float(gap.abs().mean()),
        }
    out["intrabar_range_bps"] = float(
        ((h - l) / o * 1e4).replace([np.inf, -np.inf], np.nan).dropna().mean())
    return out


# ---------------------------------------------------------------------------
# Study 3 — TWAP / order splitting
# ---------------------------------------------------------------------------
def twap_split_study(ohlcv: pd.DataFrame, *,
                     order_pct_of_daily_volume: float = 0.01,
                     n_children: int = 3,
                     impact_coef: float = 0.1) -> dict:
    """Model TWAP splitting of a large order: impact reduction vs timing risk.

    A parent order sized at ``order_pct_of_daily_volume`` of median daily volume is
    executed (a) in one bar and (b) split into ``n_children`` clips over
    consecutive bars. Per-bar drift (timing risk) is the realised hourly return
    volatility of the asset, so the impact/timing trade-off is grounded in real
    price action rather than an assumed number.
    """
    cm = CostModel(impact_coef=impact_coef)
    bar_vol_notional = ohlcv["volume"] * ohlcv["close"]
    daily_vol_notional = float(bar_vol_notional.rolling(24).sum().median())
    bar_vol_med = float(bar_vol_notional.median())
    parent_notional = order_pct_of_daily_volume * daily_vol_notional

    per_bar_drift_bps = float(ohlcv["close"].pct_change().dropna().std() * 1e4)

    decomp = twap_cost_bps(parent_notional, bar_vol_med,
                           n_children=n_children, cost_model=cm,
                           per_bar_drift_bps=per_bar_drift_bps)
    decomp.update({
        "parent_notional": parent_notional,
        "bar_volume_notional": bar_vol_med,
        "participation_oneshot": (parent_notional / bar_vol_med) if bar_vol_med else 0.0,
        "per_bar_drift_bps": per_bar_drift_bps,
        "order_pct_of_daily_volume": order_pct_of_daily_volume,
        "impact_coef": impact_coef,
    })
    return decomp


# ---------------------------------------------------------------------------
# Study 4 — fee tiers by account size
# ---------------------------------------------------------------------------
def fee_tier_study(df: pd.DataFrame, *,
                   params: Optional[TsmomParams] = None,
                   account_sizes_usd: Optional[list] = None,
                   daily_turnover_multiple: float = 0.5,
                   slippage_bps: float = 5.0,
                   initial_equity: float = 10_000.0) -> dict:
    """Net TSMOM returns under each Bybit fee tier implied by account size.

    30-day volume is estimated as ``account_equity × daily_turnover_multiple × 30``
    and mapped to a VIP tier via :func:`bybit_fee_tier`. Each tier's taker fee is
    plugged into the cost model and the book is re-priced, isolating the fee
    component of net return. (Entries here are taker; the limit study above shows
    the maker path.) Larger accounts both pay less taker and unlock maker rebates.
    """
    p = params or TsmomParams()
    sizes = account_sizes_usd or [10_000, 1_000_000, 25_000_000,
                                  150_000_000, 1_500_000_000]
    pos, fwd_ret, turnover, direction = _tsmom_components(df, p)
    gross = pos * fwd_ret

    rows = []
    for equity in sizes:
        vol_30d = equity * daily_turnover_multiple * 30.0
        tier = bybit_fee_tier(vol_30d)
        cost_bps = tier["taker_bps"] + slippage_bps
        cost_series = turnover * (cost_bps / 10_000.0)
        net = gross - cost_series
        stats = _book_metrics(net, direction, p, initial_equity)
        rows.append({
            "account_size_usd": equity,
            "est_30d_volume_usd": vol_30d,
            "tier": tier["tier"],
            "label": tier["label"],
            "taker_bps": tier["taker_bps"],
            "maker_bps": tier["maker_bps"],
            "round_trip_cost_bps": cost_bps,
            # Additive total cost paid as a fraction of equity (Σ turnover·cost).
            # Unlike compounded total_return this is strictly monotonic in the fee
            # tier, so it's the rigorous "lower tier = cheaper" measure.
            "total_cost_drag": float(cost_series.sum()),
            **stats,
        })
    base = rows[0]["total_return"]
    base_drag = rows[0]["total_cost_drag"]
    for r in rows:
        r["return_uplift_vs_retail"] = r["total_return"] - base
        r["cost_drag_saving_vs_retail"] = base_drag - r["total_cost_drag"]
    return {"tiers": rows, "n_fee_tiers": len(BYBIT_FEE_TIERS)}


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def run_full_study(ohlcv: pd.DataFrame, symbol: str, *,
                   params: Optional[TsmomParams] = None,
                   maker_fill_prob: float = 0.70) -> dict:
    """Run all four studies on one symbol's OHLCV."""
    p = params or TsmomParams()
    cm = CostModel()
    return {
        "symbol": symbol,
        "n_bars": len(ohlcv),
        "tsmom_lookback": p.lookback,
        "limit_vs_market": limit_vs_market_tsmom(
            ohlcv, params=p, cost_model=cm, maker_fill_prob=maker_fill_prob),
        "fill_prob_sweep": fill_prob_sweep(ohlcv, params=p, cost_model=cm),
        "entry_timing": entry_timing(ohlcv),
        "twap_split": twap_split_study(ohlcv),
        "fee_tiers": fee_tier_study(ohlcv, params=p),
    }
