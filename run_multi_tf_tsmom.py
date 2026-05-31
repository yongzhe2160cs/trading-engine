#!/usr/bin/env python3
"""
Multi-timeframe TSMOM signal-combination study.

Question: does combining the TSMOM direction across timeframes (1h / 4h / daily /
weekly) beat the best *single* timeframe — higher Sharpe, shallower drawdown —
with the improvement surviving the project's statistical discipline (HAC t-stat +
stationary-bootstrap Sharpe CI)?

Every config is sized identically on the 1h execution grid (inverse-vol target,
leverage cap 1.0, daily rebalance); the ONLY difference is the direction series,
so any edge difference is attributable to the signal combination alone. All
configs are evaluated on the common, fully-warmed window (the weekly leg's long
warmup is the binding constraint) so the comparison is apples-to-apples.

For the "improve HAC-significant Sharpe" gate we report, per config:
  * annualised Sharpe, HAC (Newey-West) t-stat + p-value, bootstrap 95% Sharpe CI,
  * max drawdown,
and for each ensemble/filter we additionally run a PAIRED stationary bootstrap of
the Sharpe *difference* vs the best single timeframe — an ensemble only "wins" if
it is itself HAC-significant AND its Sharpe edge over the best single TF is
bootstrap-significant (CI of the difference excludes 0).

Run: .venv/bin/python run_multi_tf_tsmom.py --dir data/cache --n-boot 5000
"""

from __future__ import annotations
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import pandas as pd

from config.settings import TIMEFRAME, TAKER_FEE_BPS, SLIPPAGE_BPS, FUNDING_BPS
from data.csv_loader import load_multiple_csv
from strategy.multi_tf_tsmom import (
    DEFAULT_AGREEMENT_TFS,
    SizingParams,
    build_config_returns,
)
from analysis.significance import (
    significance_report,
    annualised_sharpe,
    stationary_bootstrap_indices,
)

MAJORS = ["BTC_USDT_USDT", "ETH_USDT_USDT", "SOL_USDT_USDT"]
PERIODS_PER_YEAR = 365  # daily returns
SINGLE_TFS = ("1h", "4h", "1D", "1W")
ENSEMBLES = ("equal", "vol", "majority", "agree_all3")


def to_daily(net_hourly: pd.Series) -> pd.Series:
    """Compound an hourly net-return series into daily net returns."""
    return net_hourly.resample("1D").apply(lambda r: (1.0 + r).prod() - 1.0)


def max_drawdown(daily: pd.Series) -> float:
    eq = (1.0 + daily.fillna(0.0)).cumprod()
    return float(((eq - eq.cummax()) / eq.cummax()).min()) if len(eq) else 0.0


def paired_sharpe_diff_ci(a, b, periods_per_year, n_boot=5000, alpha=0.05, seed=0):
    """Stationary-bootstrap CI for Sharpe(a) - Sharpe(b) on a COMMON sample
    (a, b are aligned, same length). Resampling the same block indices for both
    legs preserves their cross-correlation, so the CI reflects the paired
    difference, not two independent noisy Sharpes."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m], b[m]
    n = len(a)
    if n < 3:
        return {
            "diff": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "p_diff_le_0": float("nan"),
        }
    avg_block = max(2.0, float(round(n ** (1.0 / 3.0))))
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = stationary_bootstrap_indices(n, avg_block, rng)
        diffs[i] = annualised_sharpe(a[idx], periods_per_year) - annualised_sharpe(
            b[idx], periods_per_year
        )
    lo, hi = np.quantile(diffs, [alpha / 2.0, 1.0 - alpha / 2.0])
    point = annualised_sharpe(a, periods_per_year) - annualised_sharpe(b, periods_per_year)
    return {
        "diff": float(point),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "p_diff_le_0": float((diffs <= 0.0).mean()),
    }


def common_window(daily_by_cfg: dict[str, pd.Series]) -> pd.DataFrame:
    """Align every config's daily returns on their common fully-warmed window.
    A config is 'trading' from its first non-zero daily return; the book starts
    once every config has warmed up."""
    frame = pd.DataFrame(daily_by_cfg)
    starts = []
    for c in frame.columns:
        nz = frame[c].to_numpy() != 0.0
        starts.append(frame.index[np.argmax(nz)] if nz.any() else frame.index[0])
    start = max(starts)
    return frame[frame.index >= start].dropna(how="any")


def evaluate_symbol(
    name: str, df: pd.DataFrame, sizing: SizingParams, fee, slip, funding, n_boot
) -> dict:
    """Build all configs for one asset, align on the common window, and report."""
    nets = build_config_returns(
        df, sizing=sizing, fee_bps=fee, slippage_bps=slip, funding_bps=funding
    )
    daily = {c: to_daily(s) for c, s in nets.items()}
    frame = common_window(daily)
    return _report_frame(name, frame, n_boot)


def _report_frame(name: str, frame: pd.DataFrame, n_boot: int) -> dict:
    reps = {}
    for c in frame.columns:
        rep = significance_report(
            frame[c].to_numpy(), PERIODS_PER_YEAR, label=c, n_boot=n_boot, seed=0
        )
        rep["max_dd"] = max_drawdown(frame[c])
        reps[c] = rep

    # best single timeframe by Sharpe (the bar each ensemble must clear)
    best_tf = max(SINGLE_TFS, key=lambda t: reps[t]["sharpe_ann"])

    print(
        f"\n{name}  —  common window {frame.index[0].date()} -> "
        f"{frame.index[-1].date()} ({len(frame)} days)"
    )
    print("-" * 116)
    print(
        f"  {'config':<12} {'Sharpe':>7} {'maxDD':>8} {'HAC t':>7} "
        f"{'HAC p':>7} {'boot 95% CI':>18} {'P(SR<=0)':>9}  sig"
    )
    for c in list(SINGLE_TFS) + list(ENSEMBLES):
        r = reps[c]
        star = "*" if c == best_tf else " "
        sig = "YES" if r["significant_5pct"] else "no"
        print(
            f" {star}{c:<12} {r['sharpe_ann']:>+7.2f} {r['max_dd']*100:>+7.1f}% "
            f"{r['nw_t']:>+7.2f} {r['nw_p']:>7.3f} "
            f"[{r['boot_ci_low']:>+5.2f},{r['boot_ci_high']:>+5.2f}]"
            f"{'':>5} {r['boot_p_sharpe_le_0']:>9.3f}  {sig}"
        )

    # paired Sharpe-difference test of each ensemble vs the best single TF
    print(
        f"\n  paired Sharpe edge vs best single TF ('{best_tf}', "
        f"SR={reps[best_tf]['sharpe_ann']:+.2f}):"
    )
    verdicts = {}
    for c in ENSEMBLES:
        pr = paired_sharpe_diff_ci(
            frame[c].to_numpy(), frame[best_tf].to_numpy(), PERIODS_PER_YEAR, n_boot=n_boot
        )
        improves = reps[c]["significant_5pct"] and pr["ci_low"] > 0.0
        verdicts[c] = improves
        tag = "IMPROVES" if improves else "no improvement"
        print(
            f"    {c:<12} dSharpe={pr['diff']:>+5.2f}  "
            f"95% CI=[{pr['ci_low']:>+5.2f},{pr['ci_high']:>+5.2f}]  "
            f"P(d<=0)={pr['p_diff_le_0']:.3f}  -> {tag}"
        )

    # agreement-filter read: does the all-3-agree gate beat the ungated equal book?
    a_dd, e_dd = reps["agree_all3"]["max_dd"], reps["equal"]["max_dd"]
    print(
        f"\n  agreement filter (all of {DEFAULT_AGREEMENT_TFS} agree): "
        f"Sharpe {reps['agree_all3']['sharpe_ann']:+.2f} vs equal "
        f"{reps['equal']['sharpe_ann']:+.2f}; maxDD {a_dd*100:+.1f}% vs "
        f"{e_dd*100:+.1f}%"
    )
    return {"reps": reps, "best_tf": best_tf, "verdicts": verdicts, "frame": frame}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/cache")
    ap.add_argument("--symbols", nargs="+", default=MAJORS)
    ap.add_argument("--timeframe", default=TIMEFRAME)
    ap.add_argument("--fee_bps", type=float, default=TAKER_FEE_BPS)
    ap.add_argument("--slippage_bps", type=float, default=float(SLIPPAGE_BPS))
    ap.add_argument("--funding_bps", type=float, default=float(FUNDING_BPS))
    ap.add_argument("--max_leverage", type=float, default=1.0)
    ap.add_argument("--n-boot", type=int, default=5000)
    args = ap.parse_args()

    data = load_multiple_csv(args.dir, args.symbols, args.timeframe)
    if not data:
        print("No data loaded.")
        return 1

    sizing = SizingParams(max_leverage=args.max_leverage)

    print(
        "\nMULTI-TIMEFRAME TSMOM SIGNAL COMBINATION "
        f"(daily returns, HAC t-stat + {args.n_boot}-resample stationary bootstrap)"
    )
    print("=" * 116)
    print(
        f"timeframes {SINGLE_TFS} | ensembles {ENSEMBLES} | "
        f"costs {args.fee_bps}+{args.slippage_bps} bps/turnover, "
        f"funding {args.funding_bps} bp/8h, lev cap {args.max_leverage}, daily rebalance"
    )
    print(
        "PASS = config HAC-significant (p<0.05 & boot CI>0) AND its paired Sharpe "
        "edge over the best single TF has a bootstrap CI excluding 0."
    )

    # per-asset
    per_asset_daily = {}
    results = {}
    for sym, df in data.items():
        res = evaluate_symbol(
            sym, df, sizing, args.fee_bps, args.slippage_bps, args.funding_bps, args.n_boot
        )
        results[sym] = res
        per_asset_daily[sym] = {
            c: to_daily(s)
            for c, s in build_config_returns(
                df,
                sizing=sizing,
                fee_bps=args.fee_bps,
                slippage_bps=args.slippage_bps,
                funding_bps=args.funding_bps,
            ).items()
        }

    # equal-weight majors book per config: average the per-asset daily returns
    cfgs = list(SINGLE_TFS) + list(ENSEMBLES)
    book_daily = {}
    for c in cfgs:
        legs = pd.DataFrame({s: per_asset_daily[s][c] for s in per_asset_daily})
        book_daily[c] = legs.dropna(how="any").mean(axis=1)
    book_frame = common_window(book_daily)
    print("\n" + "=" * 116)
    _report_frame("MAJORS (equal-weight book)", book_frame, args.n_boot)

    print("\n" + "=" * 116)
    print(
        "Verdict rule: only a config that clears BOTH gates (own HAC significance"
        " AND a bootstrap-significant\nSharpe edge over the best single timeframe)"
        " is worth deploying over plain single-timeframe TSMOM."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
