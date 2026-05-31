#!/usr/bin/env python3
"""
TSMOM deploy gate — one programmatic go/no-go for the TSMOM strategy, analogous
to `analysis.edge_gate` (which covers the EMA-cross strategy).

`edge_gate` runs the discrete EMA engine and fails on real data. TSMOM is a
continuous vol-targeted book and needs its own gate. This combines the project's
TWO significance frameworks into a single PASS/FAIL on the *deployable* config
(lb=720, daily rebalance, leverage cap 1.0, 3 majors), each modelled net of
conservative funding:

  1. RETURN-LEVEL bar (high power): the equal-capital 3-major book's daily return
     series is significant — HAC (Newey-West) two-sided p < 0.05 AND the
     stationary-bootstrap 95% Sharpe CI excludes 0.  (analysis.significance)
  2. FOLD bar (conservative robustness): SOL clears |t| >= 2 across folds.
     (analysis.edge_gate.verdict_from_sharpes on per-fold TSMOM Sharpes)

PASS requires BOTH. This is the §3b hard gate in LIVE_CHECKLIST, executable.

CLI: python3 -m analysis.tsmom_gate --dir data/cache
Exit code 0 if PASS, 1 otherwise (CI-friendly).
"""

from __future__ import annotations
import argparse
import sys
from pathlib import Path
from typing import Any, cast

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from config.settings import TIMEFRAME, TAKER_FEE_BPS, SLIPPAGE_BPS, FUNDING_BPS, TSMOM_DEPLOY_PARAMS
from data.csv_loader import load_multiple_csv
from strategy.tsmom import TsmomParams, tsmom_net_returns, backtest_tsmom
from analysis.significance import significance_report
from analysis.edge_gate import verdict_from_sharpes

MAJORS = ["BTC_USDT_USDT", "ETH_USDT_USDT", "SOL_USDT_USDT"]
SOL = "SOL_USDT_USDT"
# Built from TSMOM_DEPLOY_PARAMS so the gate always judges the live re-optimised config.
# cast: TSMOM_DEPLOY_PARAMS is a loosely-typed config dict (int + float values); the
# cast lets the typed TsmomParams fields accept it without widening every value to float.
DEPLOY = TsmomParams(**cast(dict[str, Any], TSMOM_DEPLOY_PARAMS))
MIN_BARS_PER_FOLD = 200


def _daily(net: pd.Series) -> pd.Series:
    return net.resample("1D").apply(lambda r: (1.0 + r).prod() - 1.0)


def _net(s, df, params, fee_bps, slippage_bps, funding_bps, iv_overlay, sentiment_overlay="none"):
    """Per-leg net returns, optionally with an alt-data overlay folded in: the
    DVOL implied-vol overlay (BTC/ETH legs; SOL passes through), or the market-wide
    Fear & Greed sentiment overlay (all legs). At most one overlay is applied; if
    both are requested, sentiment takes precedence."""
    if sentiment_overlay and sentiment_overlay != "none":
        from data.download_feargreed import load_feargreed
        from strategy.sentiment_overlay import tsmom_net_returns_sentiment

        try:
            fng = load_feargreed()["fng"].astype(float)
            return tsmom_net_returns_sentiment(
                df, fng, params, sentiment_overlay, fee_bps, slippage_bps, funding_bps
            )
        except FileNotFoundError:
            pass
    if iv_overlay and iv_overlay != "none":
        from data.download_dvol import load_dvol_csv
        from strategy.iv_overlay import tsmom_net_returns_iv

        cur = {"BTC_USDT_USDT": "BTC", "ETH_USDT_USDT": "ETH"}.get(s)
        if cur:
            try:
                dvol = load_dvol_csv(cur, "1h")["dvol_close"]
                return tsmom_net_returns_iv(
                    df, dvol, params, iv_overlay, fee_bps, slippage_bps, funding_bps
                )
            except FileNotFoundError:
                pass
    return tsmom_net_returns(df, params, fee_bps, slippage_bps, funding_bps)


def book_return_level(
    data,
    params,
    fee_bps,
    slippage_bps,
    funding_bps,
    n_boot,
    seed=0,
    iv_overlay="none",
    sentiment_overlay="none",
):
    """Return-level significance of the equal-capital majors book (daily returns).
    ``iv_overlay`` in {none,derisk,tilt} optionally folds in the DVOL signal;
    ``sentiment_overlay`` in {none,tilt,scale} optionally folds in Fear & Greed."""
    daily = {
        s: _daily(
            _net(s, df, params, fee_bps, slippage_bps, funding_bps, iv_overlay, sentiment_overlay)
        )
        for s, df in data.items()
    }
    book = pd.DataFrame(daily).dropna(how="any").mean(axis=1)
    rep = significance_report(book.to_numpy(), 365, label="MAJORS book", n_boot=n_boot, seed=seed)
    rep["passes"] = (rep["nw_p"] < 0.05) and (rep["boot_ci_low"] > 0)
    return rep


def sol_fold_verdict(df, params, fee_bps, slippage_bps, funding_bps, folds):
    """Conservative across-fold |t|>=2 verdict for SOL TSMOM."""
    n = len(df)
    bounds = [int(n * k / folds) for k in range(folds + 1)]
    sharpes = []
    for i in range(folds):
        m = backtest_tsmom(
            df.iloc[bounds[i] : bounds[i + 1]],
            params,
            fee_bps=fee_bps,
            slippage_bps=slippage_bps,
            funding_bps=funding_bps,
        )
        if m["bars_in_market"] < MIN_BARS_PER_FOLD:
            continue
        sharpes.append(m["sharpe"])
    return verdict_from_sharpes(sharpes, "SOL")


def deploy_gate(
    data,
    params=DEPLOY,
    fee_bps=TAKER_FEE_BPS,
    slippage_bps=float(SLIPPAGE_BPS),
    funding_bps=float(FUNDING_BPS),
    folds=12,
    n_boot=5000,
    iv_overlay="none",
    sentiment_overlay="none",
) -> dict:
    """Combined go/no-go. PASS iff the book is return-level significant AND SOL
    clears the fold bar. Returns both verdicts and the overall decision.
    ``iv_overlay`` / ``sentiment_overlay`` optionally fold an alt-data signal in."""
    book = book_return_level(
        data,
        params,
        fee_bps,
        slippage_bps,
        funding_bps,
        n_boot,
        iv_overlay=iv_overlay,
        sentiment_overlay=sentiment_overlay,
    )
    sol = (
        sol_fold_verdict(data[SOL], params, fee_bps, slippage_bps, funding_bps, folds)
        if SOL in data
        else {"verdict": "INSUFFICIENT", "t": None}
    )
    fold_pass = sol.get("verdict") == "PASS"
    return {
        "passed": bool(book["passes"] and fold_pass),
        "book_return_level": book,
        "sol_fold": sol,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/cache")
    ap.add_argument("--symbols", nargs="+", default=MAJORS)
    ap.add_argument("--timeframe", default=TIMEFRAME)
    ap.add_argument("--folds", type=int, default=12)
    ap.add_argument("--fee_bps", type=float, default=TAKER_FEE_BPS)
    ap.add_argument("--slippage_bps", type=float, default=float(SLIPPAGE_BPS))
    ap.add_argument("--funding_bps", type=float, default=float(FUNDING_BPS))
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument(
        "--iv-overlay",
        default="none",
        choices=["none", "derisk", "tilt"],
        help="fold the DVOL implied-vol signal into the BTC/ETH legs",
    )
    ap.add_argument(
        "--sentiment-overlay",
        default="none",
        choices=["none", "tilt", "scale"],
        help="fold the Fear & Greed sentiment signal into all legs",
    )
    args = ap.parse_args()

    data = load_multiple_csv(args.dir, args.symbols, args.timeframe)
    if SOL not in data or len(data) < 2:
        print("Need the 3 majors (incl. SOL). Download first — see README.")
        return 1

    r = deploy_gate(
        data,
        DEPLOY,
        args.fee_bps,
        args.slippage_bps,
        args.funding_bps,
        args.folds,
        args.n_boot,
        args.iv_overlay,
        args.sentiment_overlay,
    )
    b, s = r["book_return_level"], r["sol_fold"]

    print(
        f"\nTSMOM DEPLOY GATE — config lb={DEPLOY.lookback}, rebalance "
        f"{DEPLOY.rebalance} bars, lev cap {DEPLOY.max_leverage}, funding "
        f"{args.funding_bps} bps/8h, iv-overlay={args.iv_overlay}, "
        f"sentiment-overlay={args.sentiment_overlay}\n" + "=" * 78
    )
    print(
        f"  [1] return-level (book)  Sharpe={b['sharpe_ann']:+.2f}  "
        f"HAC p={b['nw_p']:.3f}  boot CI=[{b['boot_ci_low']:+.2f},"
        f"{b['boot_ci_high']:+.2f}]  -> {'PASS' if b['passes'] else 'FAIL'}"
    )
    t = s.get("t")
    print(
        f"  [2] fold test (SOL)      t={t}  verdict={s.get('verdict')}  "
        f"-> {'PASS' if s.get('verdict') == 'PASS' else 'FAIL'}"
    )
    print("=" * 78)
    print(
        f"  OVERALL: {'PASS — TSMOM clears both bars' if r['passed'] else 'FAIL — do NOT deploy'}"
    )
    return 0 if r["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
