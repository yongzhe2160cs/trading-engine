#!/usr/bin/env python3
"""
Continuous walk-forward re-optimisation of the TSMOM book.

Markets evolve; a config frozen at one point in time drifts out of regime. This
script is meant to run once a month (cron / CI). Each run:

  1. Downloads the latest 2 years of OHLCV for the 3 majors (best-effort; falls
     back to the cache and warns if the network is unavailable).
  2. Splits the window: the most recent 6 months are held out (OOS); the 18
     months before that are the in-sample (IS) tuning set.
  3. Grid-searches the deployable TSMOM params on IS (max portfolio Sharpe).
  4. Validates the winner once on the held-out OOS window.
  5. Runs the existing programmatic deploy gate on the full 2-year book.
  6. Appends the result to reopt_history.csv (parameter-stability tracking).
  7. If OOS Sharpe > 0.5 AND the deploy gate passes AND the new params have not
     drifted > 20% from the live ones, rewrites config/settings.py and commits.
     If they HAVE drifted > 20%, the change is flagged for human review and NOT
     auto-applied unless --force is given.

Flags:
  --dry-run     compute and report everything; touch no files, make no commit.
  --force       apply even when the >20% drift alert fired (records the override).
  --no-download use only the cached data (skip the network fetch).
  --no-commit   apply the config change but skip the git commit.

Usage:
  python3 run_monthly_reopt.py                 # full monthly run
  python3 run_monthly_reopt.py --dry-run       # preview, change nothing
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import config.settings as settings
from config.settings import TAKER_FEE_BPS, SLIPPAGE_BPS, FUNDING_BPS
from data.csv_loader import load_multiple_csv
from strategy.tsmom import TsmomParams
from analysis import reopt
from analysis import tsmom_gate

MAJORS = ["BTC_USDT_USDT", "ETH_USDT_USDT", "SOL_USDT_USDT"]
BINANCE_SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
CACHE = Path(__file__).parent / "data" / "cache"
SETTINGS_PATH = Path(settings.__file__)
HISTORY_PATH = Path(__file__).parent / "reopt_history.csv"

OOS_SHARPE_BAR = 0.5  # minimum held-out Sharpe to consider deploying
DRIFT_THRESHOLD = 0.20  # >20% change in any swept param flags for human review


def download_two_years() -> bool:
    """Refresh the cache with ~2 years of 1h data for the majors. Best-effort:
    returns True on success, False (with a warning) on any failure so the run can
    fall back to whatever is already cached."""
    start = datetime.now(timezone.utc) - timedelta(days=int(2 * 365.25 + 5))
    start_str = start.strftime("%Y-%m-%d")
    try:
        from data.download_binance import download

        print(f"[reopt] downloading 2y of 1h data from {start_str} …")
        start_ms = int(start.timestamp() * 1000)
        for sym in BINANCE_SYMBOLS:
            download(sym, "1h", start_ms, CACHE)
        return True
    except Exception as e:  # network / endpoint / parse — fall back to cache
        print(f"[reopt] WARNING: download failed ({e}); using cached data.")
        return False


def restrict_to_window(data: dict, last_ts, total_months: int, extra_days: float = 0.0) -> dict:
    """Trim every leg to the most recent ``total_months`` so IS+OOS see exactly
    the intended span even when the cache holds more history. ``extra_days``
    widens the span so the embargo gap between IS and OOS does not eat into the
    in-sample window."""
    start = last_ts - reopt.pd.Timedelta(
        days=total_months * reopt.DAYS_PER_MONTH + max(extra_days, 0.0)
    )
    return reopt.slice_book(data, start, last_ts + reopt.pd.Timedelta(hours=1))


def run(args) -> int:
    if not args.no_download:
        download_two_years()
    else:
        print("[reopt] --no-download: using cached data only.")

    data = load_multiple_csv(str(CACHE), MAJORS, "1h")
    if len(data) < len(MAJORS):
        print(f"[reopt] ERROR: need all majors {MAJORS} in {CACHE}.")
        return 1

    last_ts = reopt.book_last_timestamp(data)
    # Negative --embargo-days → derive the purge+embargo gap from the live config
    # (holding + vol-estimation horizons); 0 reproduces the legacy contiguous split.
    live_for_embargo = reopt.read_deploy_params(SETTINGS_PATH)
    embargo_days = (
        reopt.recommended_embargo_days(live_for_embargo)
        if args.embargo_days < 0
        else args.embargo_days
    )
    win = reopt.walk_forward_windows(
        last_ts, args.is_months, args.oos_months, embargo_days=embargo_days
    )
    book = restrict_to_window(
        data, last_ts, args.is_months + args.oos_months, extra_days=embargo_days
    )
    is_book = reopt.slice_book(book, win["is_start"], win["is_end"])
    oos_book = reopt.slice_book(book, win["oos_start"], win["oos_end"])

    print("\n" + "=" * 78)
    print(f"MONTHLY RE-OPTIMISATION — as of {last_ts.date()}")
    print("=" * 78)
    print(
        f"  IS  window : {win['is_start'].date()} → {win['is_end'].date()}  "
        f"({args.is_months} months)"
    )
    if win["embargo_days"] > 0:
        auto = " (auto)" if args.embargo_days < 0 else ""
        print(
            f"  EMBARGO    : {win['embargo_start'].date()} → {win['embargo_end'].date()}  "
            f"({win['embargo_days']:.0f}-day purge gap, dropped from both){auto}"
        )
    print(
        f"  OOS window : {win['oos_start'].date()} → {win['oos_end'].date()}  "
        f"({args.oos_months} months, held out)"
    )
    if not is_book or not oos_book:
        print("[reopt] ERROR: insufficient data to form both windows.")
        return 1

    live = reopt.read_deploy_params(SETTINGS_PATH)
    base = dict(live)  # fixed structural params come from the live config
    fee, slip, fund = args.fee_bps, args.slippage_bps, args.funding_bps

    # ── 1. optimise on IS ────────────────────────────────────────────────────
    opt = reopt.optimize_is(
        is_book, base, grid=reopt.DEFAULT_GRID, fee_bps=fee, slippage_bps=slip, funding_bps=fund
    )
    new = opt.best_params
    print("\n  IS leaderboard (top 5 by in-sample Sharpe):")
    for params, sh in opt.leaderboard[:5]:
        print(
            f"    lb={params['lookback']:>4} vol_tgt={params['target_vol']:.2f}"
            f"  Sharpe={sh:+.2f}"
        )
    print(
        f"  → IS winner: lb={new['lookback']} vol_tgt={new['target_vol']:.2f}"
        f"  IS Sharpe={opt.best_sharpe:+.2f}"
    )

    # ── 2. validate on OOS ───────────────────────────────────────────────────
    oos_sharpe = reopt.score_book(oos_book, new, fee, slip, fund)
    print(f"  → OOS Sharpe (held out): {oos_sharpe:+.2f}  " f"(bar: > {OOS_SHARPE_BAR})")

    # ── 3. deploy gate on the full 2-year book ───────────────────────────────
    print("  running deploy gate on the full 2y book …")
    gate = tsmom_gate.deploy_gate(
        book,
        TsmomParams(**new),
        fee_bps=fee,
        slippage_bps=slip,
        funding_bps=fund,
        folds=args.folds,
        n_boot=args.n_boot,
    )
    gate_passed = bool(gate["passed"])
    b = gate["book_return_level"]
    print(
        f"  → deploy gate: {'PASS' if gate_passed else 'FAIL'} "
        f"(book HAC p={b['nw_p']:.3f}, SOL fold {gate['sol_fold'].get('verdict')})"
    )

    # ── 4. drift / stability alert ────────────────────────────────────────────
    drift = reopt.param_drift(live, new, threshold=DRIFT_THRESHOLD)
    if drift["changes"]:
        print("\n  parameter drift vs. live config:")
        for k, c in drift["changes"].items():
            mark = "  ⚠️ >20%" if c["pct_change"] > DRIFT_THRESHOLD else ""
            print(f"    {k:<12} {c['old']} → {c['new']}  " f"({c['pct_change']*100:+.0f}%){mark}")
    flagged = drift["flagged"]

    # ── 5. decision ────────────────────────────────────────────────────────────
    meets_bar = oos_sharpe > OOS_SHARPE_BAR and gate_passed
    changed = new != live
    if not changed:
        decision, note = "no-change", "winner equals live config"
    elif not meets_bar:
        decision, note = "rejected", (
            f"OOS {oos_sharpe:.2f}<= {OOS_SHARPE_BAR}"
            if oos_sharpe <= OOS_SHARPE_BAR
            else "deploy gate failed"
        )
    elif flagged and not args.force:
        decision, note = "flagged", (
            f"drift {drift['max_change']*100:.0f}% > {DRIFT_THRESHOLD*100:.0f}% "
            "— needs human review (re-run with --force to apply)"
        )
    else:
        decision = "apply"
        note = "drift override (--force)" if flagged else "clears bars, within drift band"

    print("\n" + "-" * 78)
    print(f"  DECISION: {decision.upper()} — {note}")
    print("-" * 78)

    # ── 6. parameter-stability history (always logged) ───────────────────────
    run_date = last_ts.strftime("%Y-%m")
    row = {
        "run_date": run_date,
        "is_start": win["is_start"].date(),
        "is_end": win["is_end"].date(),
        "oos_start": win["oos_start"].date(),
        "oos_end": win["oos_end"].date(),
        **{k: new[k] for k in reopt.PARAM_KEYS if k in new},
        "is_sharpe": round(opt.best_sharpe, 3),
        "oos_sharpe": round(oos_sharpe, 3),
        "gate_passed": gate_passed,
        "flagged": flagged,
        "applied": decision == "apply",
        "note": note,
    }
    if args.dry_run:
        print(f"\n[reopt] --dry-run: would log to {HISTORY_PATH.name}: {row}")
        print("[reopt] --dry-run: no files changed, no commit made.")
        return 0

    reopt.append_history(HISTORY_PATH, row)
    print(f"[reopt] logged result to {HISTORY_PATH.name}")

    # ── 7. apply + commit ──────────────────────────────────────────────────────
    if decision != "apply":
        print(f"[reopt] config unchanged ({decision}).")
        return 0

    reopt.write_deploy_params(SETTINGS_PATH, new)
    print(
        f"[reopt] updated {SETTINGS_PATH.name}: "
        f"lookback={new['lookback']}, target_vol={new['target_vol']}"
    )

    if args.no_commit:
        print("[reopt] --no-commit: config updated but not committed.")
        return 0

    msg = (
        f"Monthly reopt {run_date}: lookback={new['lookback']}, " f"vol_target={new['target_vol']}"
    )
    try:
        subprocess.run(
            ["git", "add", str(SETTINGS_PATH), str(HISTORY_PATH)],
            check=True,
            cwd=Path(__file__).parent,
        )
        subprocess.run(["git", "commit", "-m", msg], check=True, cwd=Path(__file__).parent)
        print(f"[reopt] committed: {msg}")
    except subprocess.CalledProcessError as e:
        print(
            f"[reopt] WARNING: git commit failed ({e}). Config is updated "
            "on disk; commit manually."
        )
    return 0


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="report what would change; touch no files, make no commit",
    )
    ap.add_argument(
        "--force", action="store_true", help="apply even when the >20%% drift alert fires"
    )
    ap.add_argument(
        "--no-download",
        action="store_true",
        help="use only the cached data (skip the network fetch)",
    )
    ap.add_argument(
        "--no-commit", action="store_true", help="apply the config change but skip the git commit"
    )
    ap.add_argument("--is-months", type=int, default=18, help="in-sample months")
    ap.add_argument("--oos-months", type=int, default=6, help="out-of-sample months")
    ap.add_argument(
        "--embargo-days",
        type=float,
        default=-1.0,
        help="purge+embargo gap (days) between IS and OOS; <0 = auto from the "
        "live config (recommended), 0 = contiguous (legacy)",
    )
    ap.add_argument("--folds", type=int, default=12, help="deploy-gate folds")
    ap.add_argument("--n-boot", type=int, default=2000, help="deploy-gate bootstrap resamples")
    ap.add_argument("--fee_bps", type=float, default=TAKER_FEE_BPS)
    ap.add_argument("--slippage_bps", type=float, default=float(SLIPPAGE_BPS))
    ap.add_argument("--funding_bps", type=float, default=float(FUNDING_BPS))
    args = ap.parse_args()
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
