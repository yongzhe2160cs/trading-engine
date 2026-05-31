#!/usr/bin/env python3
"""
Compare strategy performance with and without the ADX(14) > 25 filter.

Runs on multiple synthetic seeds to get a robust comparison, then saves
a summary table and HTML report to results/.

Usage:
    python run_adx_compare.py [--days 365] [--seeds 42 7 13 99 55]
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from run_dryrun import make_price_series
from backtest.engine import run_backtest
from config.settings import StrategyParams, RESULTS_DIR
from utils.logger import get_logger

log = get_logger("adx_compare")


def compare_one(df: pd.DataFrame, symbol: str) -> dict:
    """Return metrics for both ADX-on and ADX-off on the same data."""
    p_on = StrategyParams(adx_filter=True, adx_threshold=25.0)
    p_off = StrategyParams(adx_filter=False)

    r_on = run_backtest(df, symbol, params=p_on)
    r_off = run_backtest(df, symbol, params=p_off)

    def _f(m, k):
        v = m.get(k, "0%").replace("%", "")
        try:
            return float(v)
        except (ValueError, TypeError):
            return 0.0

    m_on = r_on.metrics()
    m_off = r_off.metrics()

    return {
        "adx_on_return": _f(m_on, "total_return"),
        "adx_on_sharpe": _f(m_on, "sharpe_daily"),
        "adx_on_maxdd": _f(m_on, "max_drawdown"),
        "adx_on_winrate": _f(m_on, "win_rate"),
        "adx_on_trades": m_on.get("n_trades", 0),
        "adx_off_return": _f(m_off, "total_return"),
        "adx_off_sharpe": _f(m_off, "sharpe_daily"),
        "adx_off_maxdd": _f(m_off, "max_drawdown"),
        "adx_off_winrate": _f(m_off, "win_rate"),
        "adx_off_trades": m_off.get("n_trades", 0),
        "return_delta": _f(m_on, "total_return") - _f(m_off, "total_return"),
        "sharpe_delta": _f(m_on, "sharpe_daily") - _f(m_off, "sharpe_daily"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=365)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 13, 99, 55])
    args = ap.parse_args()

    rows = []
    for seed in args.seeds:
        df = make_price_series(days=args.days, seed=seed)
        sym = f"BTC/synth/seed={seed}"
        log.info(f"Running seed={seed}…")
        row = compare_one(df, sym)
        row["seed"] = seed
        rows.append(row)

    df_out = pd.DataFrame(rows)

    print("\n" + "=" * 80)
    print("  ADX Filter Comparison (5 synthetic seeds)")
    print("=" * 80)

    cols_show = [
        "seed",
        "adx_on_trades",
        "adx_on_return",
        "adx_on_sharpe",
        "adx_on_maxdd",
        "adx_off_trades",
        "adx_off_return",
        "adx_off_sharpe",
        "adx_off_maxdd",
        "sharpe_delta",
    ]
    print(df_out[cols_show].to_string(index=False, float_format="{:.2f}".format))

    # Aggregates
    print("\n  Mean across seeds:")
    for col in [
        "adx_on_return",
        "adx_off_return",
        "adx_on_sharpe",
        "adx_off_sharpe",
        "adx_on_maxdd",
        "adx_off_maxdd",
        "sharpe_delta",
    ]:
        print(f"    {col:<22}: {df_out[col].mean():+.3f}")

    adx_wins = (df_out["sharpe_delta"] > 0).sum()
    adx_total = len(df_out)
    print(
        f"\n  ADX improves Sharpe in {adx_wins}/{adx_total} seeds "
        f"({'prefer ADX ON' if adx_wins > adx_total // 2 else 'prefer ADX OFF'})"
    )

    # Verify how many bars have ADX > 25 on one sample
    from strategy.indicators import add_indicators

    p_on = StrategyParams(adx_filter=True)
    sample_df = make_price_series(days=365, seed=42)
    enriched = add_indicators(sample_df, p_on)
    pct_trending = (enriched["adx"] > 25).mean()
    print(f"\n  Pct of 1h bars with ADX > 25 (seed=42): {pct_trending:.1%}")
    print(f"  Median ADX value: {enriched['adx'].median():.1f}")

    df_out.to_csv(RESULTS_DIR / "adx_compare.csv", index=False)
    print("\n  Saved: results/adx_compare.csv")
    print("=" * 80)


if __name__ == "__main__":
    main()
