#!/usr/bin/env python3
"""
ML next-period return predictor vs the locked TSMOM baseline — does a gradient-
boosting model trained on the engine's own features have a *genuine, deployable*
edge, judged by the exact same return-level significance gate as TSMOM?

The discipline (identical to run_iv_overlay_compare / run_tsmom_holdout):
  * The ML signal is produced by strict expanding-window walk-forward CV
    (strategy.ml_model) — every prediction is out-of-sample. There is no in-sample
    Sharpe anywhere in this report.
  * The OOS signal is traded with the SAME vol-targeting and the SAME costs as the
    TSMOM book (fee + slippage on turnover, funding on held notional), so the only
    thing that differs between "ml" and "tsmom" is the *direction* decision. That
    isolates the ML edge from sizing/cost artefacts.
  * Both books are compared over the IDENTICAL OOS window (the union of the
    walk-forward test folds), full-period and on a recent pseudo-live holdout.
  * Edge verdict = significant_5pct (HAC p<0.05 AND bootstrap Sharpe CI low > 0)
    AND OOS Sharpe strictly above the TSMOM baseline. Anything less is refuted.

Run:  python3 run_ml_signal_compare.py --dir data/cache
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import pandas as pd

from config.settings import TIMEFRAME, TAKER_FEE_BPS, SLIPPAGE_BPS, FUNDING_BPS
from strategy.ml_features import load_feature_panel, stack_panel
from strategy.ml_model import MLParams, walk_forward_predict, classification_metrics
from strategy.tsmom import TsmomParams, tsmom_signals, realised_vol, funding_drag
from analysis.significance import significance_report, annualised_sharpe

MAJORS = ("BTC_USDT_USDT", "ETH_USDT_USDT", "SOL_USDT_USDT")
# Same deployable TSMOM config the IV-overlay study locked to.
DEPLOY = TsmomParams(lookback=720, vol_window=336, target_vol=0.20, max_leverage=1.0, rebalance=24)


def _vol_weight(df: pd.DataFrame, p: TsmomParams) -> pd.Series:
    """The TSMOM vol-target sizing factor (>=0), independent of direction. Reused
    so the ML book and the TSMOM book size identically — only direction differs."""
    vol = realised_vol(df["close"].astype(float), p.vol_window, p.bars_per_year)
    w = (p.target_vol / vol).clip(upper=p.max_leverage)
    return w.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def _net_returns(
    df: pd.DataFrame, direction: pd.Series, weight: pd.Series, fee_bps, slippage_bps, funding_bps
) -> pd.Series:
    """Per-bar net return for a vol-targeted book given a (already daily-held)
    signed direction. Position at close of t earns t->t+1; cost on turnover +
    funding on |position| — exactly tsmom_net_returns' accounting."""
    close = df["close"].astype(float)
    fwd = close.shift(-1) / close - 1.0
    pos = (direction * weight).reindex(df.index).fillna(0.0)
    gross = pos * fwd
    cost_rate = (fee_bps + slippage_bps) / 10_000.0
    turnover = pos.diff().abs().fillna(pos.abs())
    funding = funding_drag(df.index, pos, funding_bps)
    return (gross - turnover * cost_rate - funding).fillna(0.0)


def _held_direction(raw_dir: pd.Series, index, rebalance: int) -> pd.Series:
    """Apply the same rebalance forward-fill the TSMOM book uses: the direction is
    only updated every `rebalance`-th bar and held in between (causal)."""
    d = raw_dir.reindex(index).fillna(0.0)
    if rebalance > 1:
        grid = (np.arange(len(d)) % rebalance) == 0
        d = d.where(grid).ffill().fillna(0.0)
    return d


def daily(net: pd.Series) -> pd.Series:
    return net.resample("1D").apply(lambda r: (1.0 + r).prod() - 1.0)


def book_stats(book: pd.Series, label, holdout_months, n_boot):
    d = daily(book).dropna()
    rep = significance_report(d.to_numpy(), 365, label=label, n_boot=n_boot)
    eqf = (1.0 + book).cumprod()
    full_ret = float(eqf.iloc[-1] - 1.0) if len(eqf) else 0.0
    max_dd = float(((eqf - eqf.cummax()) / eqf.cummax()).min()) if len(eqf) else 0.0
    start = book.index[-1] - pd.Timedelta(days=int(holdout_months * 30.44))
    w = book[book.index >= start]
    h_eq = (1.0 + w).cumprod()
    h_ret = float(h_eq.iloc[-1] - 1.0) if len(h_eq) else 0.0
    h_sh = annualised_sharpe(w[w != 0].to_numpy(), 24 * 365)
    return rep, full_ret, max_dd, h_ret, h_sh


def build_books(data, oos, fee_bps, slippage_bps, funding_bps, threshold, rebalance):
    """Per-asset ML and TSMOM net-return series, restricted to the OOS window, then
    averaged into equal-capital books. Returns (ml_book, tsmom_book)."""
    ml_rets, base_rets = {}, {}
    for sym, df in data.items():
        a = oos[oos["asset"] == sym]
        if a.empty:
            continue
        sig = pd.Series(a["signal"].to_numpy(), index=pd.DatetimeIndex(a["ts"]))
        # ML direction: sign of conviction past the probability threshold.
        ml_dir_raw = np.sign(sig - (2.0 * threshold - 1.0))
        weight = _vol_weight(df, DEPLOY)
        ml_dir = _held_direction(ml_dir_raw, df.index, rebalance)
        base_dir = tsmom_signals(df, DEPLOY)["direction"]

        oos_idx = df.index.isin(sig.index)
        oos_mask = pd.Series(oos_idx, index=df.index)
        ml = _net_returns(df, ml_dir, weight, fee_bps, slippage_bps, funding_bps)
        base = _net_returns(df, base_dir, weight, fee_bps, slippage_bps, funding_bps)
        ml_rets[sym] = ml[oos_mask]
        base_rets[sym] = base[oos_mask]

    ml_book = pd.DataFrame(ml_rets).dropna(how="any").mean(axis=1)
    base_book = pd.DataFrame(base_rets).dropna(how="any").mean(axis=1)
    common = ml_book.index.intersection(base_book.index)
    return ml_book.loc[common], base_book.loc[common]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/cache")
    ap.add_argument("--symbols", nargs="+", default=list(MAJORS))
    ap.add_argument("--timeframe", default=TIMEFRAME)
    ap.add_argument("--n-splits", type=int, default=8)
    ap.add_argument("--min-train-frac", type=float, default=0.4)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument(
        "--ml-rebalance",
        type=int,
        default=DEPLOY.rebalance,
        help="hold the ML signal this many bars. Default 24 matches the "
        "TSMOM deploy cadence; pass 1 to trade the model at its "
        "native next-bar horizon (the horizon it was trained on).",
    )
    ap.add_argument("--holdout-months", type=int, default=12)
    ap.add_argument("--fee_bps", type=float, default=TAKER_FEE_BPS)
    ap.add_argument("--slippage_bps", type=float, default=float(SLIPPAGE_BPS))
    ap.add_argument("--funding_bps", type=float, default=float(FUNDING_BPS))
    ap.add_argument("--n-boot", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    print("Loading feature panel from", args.dir, "...")
    panel = load_feature_panel(args.dir, tuple(args.symbols), args.timeframe)
    # Raw OHLCV (close/volume) is needed for the backtest PnL accounting.
    from data.csv_loader import load_multiple_csv

    ohlcv = load_multiple_csv(args.dir, list(args.symbols), args.timeframe)

    stacked = stack_panel(panel)
    p = MLParams(
        n_splits=args.n_splits,
        min_train_frac=args.min_train_frac,
        prob_threshold=args.threshold,
        seed=args.seed,
    )
    print(
        f"Walk-forward: {args.n_splits} expanding folds, "
        f"min_train_frac={args.min_train_frac}, pooled rows={len(stacked)}"
    )
    oos, importance = walk_forward_predict(stacked, p)

    cm = classification_metrics(oos, args.threshold)
    print(
        f"\nOOS directional accuracy: {cm['accuracy']:.4f}  "
        f"(base rate up {cm['base_rate_up']:.4f}, "
        f"edge vs majority {cm['edge_vs_base']:+.4f}, n={cm['n']})"
    )

    ml_book, base_book = build_books(
        ohlcv,
        oos,
        args.fee_bps,
        args.slippage_bps,
        args.funding_bps,
        args.threshold,
        args.ml_rebalance,
    )
    if ml_book.empty:
        print("No overlapping OOS bars across assets — cannot form book.")
        return 1

    print(
        f"\nML SIGNAL vs TSMOM BASELINE — OOS book="
        f"{'+'.join(s.split('_')[0] for s in ohlcv)}, "
        f"funding {args.funding_bps} bp/8h, {args.holdout_months}mo holdout, "
        f"ML hold={args.ml_rebalance}h"
    )
    print(
        f"OOS window: {ml_book.index[0].date()} .. {ml_book.index[-1].date()} "
        f"({len(ml_book)} bars)\n" + "=" * 104
    )
    print(
        f"  {'book':<8}{'Sharpe':>7}{'HAC p':>8}{'boot CI':>16}{'full ret':>10}"
        f"{'maxDD':>8}   {'holdout ret':>12}{'hold Sharpe':>12}{'verdict':>10}"
    )

    base_rep, base_fr, base_dd, base_hr, base_hs = book_stats(
        base_book, "tsmom", args.holdout_months, args.n_boot
    )
    ml_rep, ml_fr, ml_dd, ml_hr, ml_hs = book_stats(ml_book, "ml", args.holdout_months, args.n_boot)

    def row(rep, fr, dd, hr, hs, verdict=""):
        ci = f"[{rep['boot_ci_low']:+.2f},{rep['boot_ci_high']:+.2f}]"
        print(
            f"  {rep['label']:<8}{rep['sharpe_ann']:>+7.2f}{rep['nw_p']:>8.3f}"
            f"{ci:>16}{fr*100:>+9.1f}%{dd*100:>+7.1f}%   {hr*100:>+11.1f}%"
            f"{hs:>+12.2f}{verdict:>10}"
        )

    row(base_rep, base_fr, base_dd, base_hr, base_hs)
    genuine = ml_rep["significant_5pct"] and ml_rep["sharpe_ann"] > base_rep["sharpe_ann"]
    row(ml_rep, ml_fr, ml_dd, ml_hr, ml_hs, "EDGE" if genuine else "refuted")

    print("=" * 104)
    print("\nFEATURE IMPORTANCE (gain, summed across folds, normalised):")
    for name, val in importance.head(12).items():
        bar = "#" * int(round(val * 60))
        print(f"  {name:<16}{val*100:>6.2f}%  {bar}")

    print("\n" + "=" * 104)
    if genuine:
        print(
            "VERDICT: ML signal shows a GENUINE OOS edge over TSMOM "
            "(HAC p<0.05, boot CI>0, Sharpe>baseline). Integrate as optional mode."
        )
    else:
        why = []
        if not ml_rep["significant_5pct"]:
            why.append(
                f"not return-level significant (HAC p={ml_rep['nw_p']:.3f}, "
                f"boot CI low {ml_rep['boot_ci_low']:+.2f})"
            )
        if ml_rep["sharpe_ann"] <= base_rep["sharpe_ann"]:
            why.append(
                f"Sharpe {ml_rep['sharpe_ann']:+.2f} does not beat TSMOM "
                f"{base_rep['sharpe_ann']:+.2f}"
            )
        print("VERDICT: ML signal edge REFUTED — " + "; ".join(why) + ".")
        print(
            "Honest conclusion: the gradient booster does not add deployable edge "
            "over the locked TSMOM book on this feature set / horizon."
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
