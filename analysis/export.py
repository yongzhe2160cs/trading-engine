"""
Trade-journal export — turn a BacktestResult's trades into a tidy DataFrame /
CSV with full per-trade detail (costs, net PnL, R-multiple, hold time).

Useful for the real-data workflow: reconciliation, tax records, and ad-hoc
analysis in pandas/Excel without re-running the engine.
"""

from __future__ import annotations
from pathlib import Path

import pandas as pd


def trades_to_df(result) -> pd.DataFrame:
    """Return a DataFrame with one row per trade leg (partial-TP legs included)."""
    rows = []
    for t in result.trades:
        risk = abs(t.entry_price - t.initial_sl) * t.size
        hold_h = None
        try:
            hold_h = (t.exit_time - t.entry_time).total_seconds() / 3600
        except Exception:
            pass
        rows.append(
            {
                "symbol": t.symbol,
                "side": t.side,
                "entry_time": t.entry_time,
                "exit_time": t.exit_time,
                "hold_hours": hold_h,
                "entry_price": t.entry_price,
                "exit_price": t.exit_price,
                "size": t.size,
                "exit_reason": t.exit_reason,
                "gross_pnl": t.pnl,
                "fee": t.fee,
                "funding": t.funding,
                "net_pnl": t.net_pnl,
                "pnl_pct": t.pnl_pct,
                "R": (t.net_pnl / risk) if risk > 0 else float("nan"),
                "initial_sl": t.initial_sl,
                "initial_tp": t.initial_tp,
            }
        )
    return pd.DataFrame(rows)


def save_trades_csv(result, path: str | Path) -> Path:
    """Write the trade journal to *path* (CSV). Returns the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    trades_to_df(result).to_csv(path, index=False)
    return path
