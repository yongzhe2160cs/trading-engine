#!/usr/bin/env python3
"""
Dynamic-risk overlay comparison on REAL 5.4y BTC/ETH/SOL 1h data.

Compares the shipped baseline (all overlays off) against each dynamic-risk
overlay — portfolio VaR, drawdown de-risk, vol-regime sizing, correlation-aware
combined sizing — and the full stack, on BOTH:
  • the shared-equity multi-symbol portfolio engine (run_portfolio_backtest)
  • per-symbol single backtests (run_backtest) for the symbol-local overlays

Reports max drawdown, daily Sharpe and total return vs baseline.
Run:  .venv/bin/python run_dynamic_risk_compare.py
"""

import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from config.settings import StrategyParams, RiskParams
from data.csv_loader import load_ohlcv_csv
from backtest.engine import run_backtest, run_portfolio_backtest, _max_drawdown

CACHE = Path(__file__).parent / "data" / "cache"
FILES = {
    "BTC/USDT:USDT": CACHE / "BTC_USDT_USDT_1h.csv",
    "ETH/USDT:USDT": CACHE / "ETH_USDT_USDT_1h.csv",
    "SOL/USDT:USDT": CACHE / "SOL_USDT_USDT_1h.csv",
}
P = StrategyParams()  # shipped strategy config
BASE = RiskParams()  # shipped risk config (all overlays OFF)

# Overlay scenarios (each derived from BASE so only the overlay changes).
SCENARIOS = {
    "baseline": BASE,
    "vol_regime": replace(BASE, vol_regime_enable=True),
    "drawdown_derisk": replace(
        BASE, dd_scale_enable=True, max_total_dd=0.99
    ),  # let overlay manage DD
    "portfolio_VaR": replace(BASE, var_enable=True, var_limit=0.04),
    "corr_combined": replace(BASE, corr_combined_enable=True),
    "ALL_overlays": replace(
        BASE,
        vol_regime_enable=True,
        dd_scale_enable=True,
        var_enable=True,
        var_limit=0.04,
        corr_combined_enable=True,
        max_total_dd=0.99,
    ),
}


def _load():
    dfs = {}
    for sym, fp in FILES.items():
        dfs[sym] = load_ohlcv_csv(str(fp))
    return dfs


def main():
    dfs = _load()
    for sym, df in dfs.items():
        print(f"  {sym}: {len(df)} bars  {df.index[0].date()} → {df.index[-1].date()}")
    print()

    # ── Portfolio (shared equity + shared risk) ───────────────────────────
    print("=" * 78)
    print("SHARED-EQUITY PORTFOLIO (BTC+ETH+SOL, one risk budget)")
    print("=" * 78)
    print(
        f"{'scenario':<18} {'return':>10} {'sharpeD':>9} {'maxDD':>9} {'trades':>7}"
        f"  {'ΔsharpeD':>9} {'ΔmaxDD':>9}"
    )
    base_m = None
    for name, rp in SCENARIOS.items():
        res = run_portfolio_backtest(dfs, params=P, risk_params=rp)
        m = res["metrics"]
        if base_m is None and name == "baseline":
            base_m = m
        d_sh = m["sharpe_daily"] - base_m["sharpe_daily"]
        d_dd = m["max_drawdown"] - base_m["max_drawdown"]  # +ve = shallower (better)
        print(
            f"{name:<18} {m['total_return']:>9.2%} {m['sharpe_daily']:>9.3f} "
            f"{m['max_drawdown']:>8.2%} {m['n_trades']:>7d}  "
            f"{d_sh:>+9.3f} {d_dd:>+8.2%}"
        )

    # ── Per-symbol single backtests for symbol-local overlays ─────────────
    print()
    print("=" * 78)
    print("PER-SYMBOL (single-equity) — vol_regime & drawdown_derisk")
    print("=" * 78)
    for sym, df in dfs.items():
        rb = run_backtest(df, sym, params=P, risk_params=BASE)
        eq_b = rb.equity_curve
        ret_b = eq_b.iloc[-1] / eq_b.iloc[0] - 1.0
        dd_b = _max_drawdown(eq_b)
        m_b = rb.metrics()
        print(f"\n{sym}")
        print(f"  {'scenario':<18} {'return':>10} {'sharpeD':>9} {'maxDD':>9} {'trades':>7}")
        print(
            f"  {'baseline':<18} {ret_b:>9.2%} {float(m_b['sharpe_daily']):>9.3f} "
            f"{dd_b:>8.2%} {m_b['n_trades']:>7d}"
        )
        for name in ("vol_regime", "drawdown_derisk"):
            r = run_backtest(df, sym, params=P, risk_params=SCENARIOS[name])
            eq = r.equity_curve
            ret = eq.iloc[-1] / eq.iloc[0] - 1.0
            dd = _max_drawdown(eq)
            m = r.metrics()
            print(
                f"  {name:<18} {ret:>9.2%} {float(m['sharpe_daily']):>9.3f} "
                f"{dd:>8.2%} {m['n_trades']:>7d}"
            )


if __name__ == "__main__":
    main()
