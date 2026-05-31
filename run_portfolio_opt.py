#!/usr/bin/env python3
"""
Optimal portfolio construction over the BTC/ETH/SOL TSMOM sleeves.

Backtests four construction methods head-to-head against the equal-capital
baseline on real cached data, reporting Sharpe / maxDD / turnover / return:

  1. Fractional (half) Kelly    — size TOTAL risk by μ/σ² vs the fixed vol target
  2. Minimum-variance (MVO)     — scipy SLSQP, wᵀΣw, max-weight cap
  3. Risk parity (inverse-vol)  — equal risk contribution, vs equal-weight & MVO
  4. Turnover-penalised MVO     — add λ‖w−w_prev‖₁; does it cut rebalancing?

All weights are rolling, daily-rebalanced and leak-free (fitted on strictly
prior bars). See analysis/portfolio_opt.py for the construction + cost model.

Run: python3 run_portfolio_opt.py --dir data/cache --window 720 --rebalance 24
"""

from __future__ import annotations
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from config.settings import SYMBOLS, TIMEFRAME, TAKER_FEE_BPS, SLIPPAGE_BPS
from data.csv_loader import load_multiple_csv
from strategy.tsmom import TsmomParams
from analysis.portfolio_opt import (
    sleeve_returns,
    build_weights,
    backtest_weighted,
    kelly_fraction,
    kelly_leverage_series,
    book_metrics,
)
from analysis.edge_gate import verdict_from_sharpes


def _fold_sharpes(net, folds: int):
    """Per-fold Sharpe of a net-return stream (the edge_gate statistic)."""
    n = len(net)
    b = [int(n * k / folds) for k in range(folds + 1)]
    out = []
    for i in range(folds):
        seg = net.iloc[b[i] : b[i + 1]]
        if len(seg) < 2:
            continue
        out.append(book_metrics(seg)["sharpe"])
    return out


def _row(name, m, base_sharpe):
    delta = m["sharpe"] - base_sharpe
    return (
        f"  {name:<22} Sharpe={m['sharpe']:+.2f} ({delta:+.2f})  "
        f"maxDD={m['max_drawdown']*100:5.1f}%  ret={m['total_return']*100:+7.1f}%  "
        f"turnover={m.get('avg_weight_turnover', 0.0):.4f}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/cache")
    ap.add_argument("--symbols", nargs="+", default=SYMBOLS)
    ap.add_argument("--timeframe", default=TIMEFRAME)
    ap.add_argument("--lookback", type=int, default=720)
    ap.add_argument("--vol_window", type=int, default=336)
    ap.add_argument("--rebalance", type=int, default=24, help="bars between rebalances (24=daily)")
    ap.add_argument("--window", type=int, default=720, help="estimation window for weights (bars)")
    ap.add_argument("--w_max", type=float, default=0.6, help="max capital weight per asset")
    ap.add_argument("--turnover_lambda", type=float, default=0.02)
    ap.add_argument("--fee_bps", type=float, default=TAKER_FEE_BPS)
    ap.add_argument("--slippage_bps", type=float, default=float(SLIPPAGE_BPS))
    ap.add_argument("--funding_bps", type=float, default=0.0)
    ap.add_argument("--folds", type=int, default=12)
    args = ap.parse_args()

    data = load_multiple_csv(args.dir, args.symbols, args.timeframe)
    if not data or len(data) < 2:
        print("Need >= 2 symbols of data.")
        return 1

    params = TsmomParams(
        lookback=args.lookback, vol_window=args.vol_window, rebalance=args.rebalance
    )
    rets = sleeve_returns(data, params, args.fee_bps, args.slippage_bps, args.funding_bps)
    cost_bps = args.fee_bps + args.slippage_bps
    syms = list(rets.columns)

    print(
        f"\nPORTFOLIO CONSTRUCTION — TSMOM sleeves "
        f"(lb={args.lookback} vw={args.vol_window} rebal={args.rebalance}h)"
    )
    print(
        f"{len(syms)} assets, {len(rets)} common bars, cost={cost_bps:.1f}bps/turnover\n" + "=" * 90
    )

    # ── baseline: equal capital ──────────────────────────────────────────────
    w_eq = build_weights(rets, "equal", args.window, args.rebalance)
    base = backtest_weighted(rets, w_eq, cost_bps)
    base_sh = base["sharpe"]

    # ── 2 & 3: min-variance, risk parity ─────────────────────────────────────
    w_iv = build_weights(rets, "inverse_vol", args.window, args.rebalance, w_max=args.w_max)
    w_mv = build_weights(rets, "min_variance", args.window, args.rebalance, w_max=args.w_max)
    w_to = build_weights(
        rets,
        "min_variance",
        args.window,
        args.rebalance,
        w_max=args.w_max,
        turnover_lambda=args.turnover_lambda,
    )
    rp = backtest_weighted(rets, w_iv, cost_bps)
    mv = backtest_weighted(rets, w_mv, cost_bps)
    to = backtest_weighted(rets, w_to, cost_bps)

    print("WEIGHTING SCHEMES (vs equal-weight baseline; Δ = Sharpe change)")
    print(_row("equal-weight (base)", base, base_sh))
    print(_row("risk parity (1/vol)", rp, base_sh))
    print(_row("min-variance (MVO)", mv, base_sh))
    print(_row("MVO + turnover pen.", to, base_sh))
    print(
        "\n  avg capital weights:  "
        + "  ".join(
            f"{s[:3]}: eq={w_eq[s].mean():.2f} rp={w_iv[s].mean():.2f} " f"mvo={w_mv[s].mean():.2f}"
            for s in syms
        )
    )
    chg = (
        (to["avg_weight_turnover"] / mv["avg_weight_turnover"] - 1) * 100
        if mv["avg_weight_turnover"] > 0
        else 0.0
    )
    print(
        f"  TURNOVER PENALTY: MVO turnover {mv['avg_weight_turnover']:.4f} → "
        f"{to['avg_weight_turnover']:.4f}/bar ({chg:+.0f}% turnover), "
        f"Sharpe {mv['sharpe']:+.2f} → {to['sharpe']:+.2f}"
    )

    # ── 1: fractional Kelly on the equal-weight book ─────────────────────────
    print("\n" + "=" * 90)
    print("FRACTIONAL (HALF) KELLY — total-risk sizing vs fixed vol-target")
    print("  per-sleeve Kelly diagnostics (full history):")
    for s in syms:
        k = kelly_fraction(rets[s])
        pr = k["payoff_ratio"]
        pr_s = f"{pr:.2f}" if pr != float("inf") else "inf"
        print(
            f"    {s[:3]:<4} win={k['win_rate']*100:4.1f}%  payoff={pr_s:>5}  "
            f"f*_bernoulli={k['kelly_bernoulli']:+.3f}  "
            f"Kelly-lev={k['kelly_leverage']:.2f}  half={k['half_kelly_leverage']:.2f}"
        )

    base_net = base["net_returns"]
    L = kelly_leverage_series(base_net, args.window, args.rebalance, fraction=0.5)
    kelly_net = (L * base_net).fillna(0.0)
    km = book_metrics(kelly_net)
    print("\n  fixed vol-target (base): " + _row("", base, base_sh).strip())
    print(
        f"  half-Kelly scaled      : Sharpe={km['sharpe']:+.2f} "
        f"({km['sharpe']-base_sh:+.2f})  maxDD={km['max_drawdown']*100:5.1f}%  "
        f"ret={km['total_return']*100:+7.1f}%  avg-lev={L.mean():.2f}"
    )

    # ── walk-forward significance per scheme ─────────────────────────────────
    print("\n" + "=" * 90)
    print(f"WALK-FORWARD ({args.folds} folds, edge_gate t-ratio, bar |t|>=2)")
    for name, m in [
        ("equal-weight", base),
        ("risk parity", rp),
        ("min-variance", mv),
        ("MVO+turnover", to),
        ("half-Kelly", {"net_returns": kelly_net}),
    ]:
        sh = _fold_sharpes(m["net_returns"], args.folds)
        v = verdict_from_sharpes(sh, name)
        print(
            f"  {name:<16} verdict={v['verdict']:<12} "
            f"mean={v.get('mean')}  t={v.get('t')}  folds={v.get('n_folds')}"
        )

    print("\n" + "=" * 90)
    print("Read: equal-weight is the honest baseline. Risk parity / MVO only win")
    print("if Δ-Sharpe > 0 AND they survive the walk-forward; the turnover penalty")
    print("is judged on whether it cuts rebalancing without giving back the edge.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
