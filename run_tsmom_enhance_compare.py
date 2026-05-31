#!/usr/bin/env python3
"""
Rigorous evaluation of TSMOM signal enhancements vs the locked deployable
baseline — same statistical discipline as the original TSMOM validation.

Baseline = the deployed config (lb=720, vw=336, vol-target 20%, lev cap 1.0,
daily rebalance), net of conservative funding, on the equal-capital BTC/ETH/SOL
book. Four pre-registered, economically-motivated enhancement families:

  1. decay     — exp-decay weighting of the lookback returns (recent weighted more)
  2. skip       — skip the most recent N bars before measuring momentum (12-1 style)
  3. multiscale — vol-target on vol estimated at 1h/4h/daily, averaged
  4. regime     — DVOL implied-vol overlay as a continuous low-IV-regime position
                  weight (derisk / tilt), via analysis.tsmom_gate's iv path

For every variant we report the SAME battery used to validate the baseline:
  • book return-level significance — HAC (Newey-West) p, stationary-bootstrap 95%
    Sharpe CI, annualised Sharpe (analysis.significance)
  • SOL across-fold |t| (analysis.edge_gate)        → the deploy gate's two bars
  • recent-holdout OOS Sharpe (last 12 months, no refit)
  • maxDD

…PLUS the decisive incremental test the baseline never needed:
  • PAIRED HAC test on (variant_book − baseline_book) daily returns. An enhancement
    is only worth keeping if it adds significant value OVER the baseline, not merely
    survives on its own. KEEP iff that paired HAC p < 0.05 with positive mean AND the
    variant still clears the deploy gate. Anything else is refuted/neutral.

Pre-registering a SMALL fixed set per family (no grid search) keeps this honest;
the paired test + the conservative keep rule guard against the multiple-comparison
fishing that an open sweep would invite.

Run: python3 run_tsmom_enhance_compare.py --dir data/cache
"""

from __future__ import annotations
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd

from config.settings import TIMEFRAME, TAKER_FEE_BPS, SLIPPAGE_BPS, FUNDING_BPS
from data.csv_loader import load_multiple_csv
from strategy.tsmom import TsmomParams
from analysis.significance import significance_report, annualised_sharpe
from analysis.tsmom_gate import sol_fold_verdict, _daily, _net, SOL, MAJORS

DEPLOY = TsmomParams(lookback=720, vol_window=336, target_vol=0.20, max_leverage=1.0, rebalance=24)


def _variants() -> dict:
    """Pre-registered enhancement configs, keyed by label. Each is the DEPLOY
    config with exactly one family of knobs turned on (plus a couple combined)."""
    base = dict(vol_window=336, target_vol=0.20, max_leverage=1.0, rebalance=24)
    V: dict = {}
    # 1. decay weighting (halflife as a fraction of the 720-bar lookback)
    for hl in (180, 360, 720):
        V[f"decay hl={hl}"] = TsmomParams(lookback=720, decay_halflife=hl, **base)
    # 2. skip-period momentum (skip 1d / 2d / 7d)
    for sk in (24, 48, 168):
        V[f"skip={sk}"] = TsmomParams(lookback=720, skip=sk, **base)
    # 3. multi-scale vol targeting
    V["multiscale 1h/4h/1d"] = TsmomParams(lookback=720, vol_scales=(1, 4, 24), **base)
    V["multiscale 1h/1d"] = TsmomParams(lookback=720, vol_scales=(1, 24), **base)
    # combined best-of (only meaningful if individuals look promising)
    V["skip=48 + decay hl=360"] = TsmomParams(lookback=720, skip=48, decay_halflife=360, **base)
    return V


def _book_daily(data, params, fee_bps, slip, fund, iv_overlay="none") -> pd.Series:
    """Equal-capital majors book, daily net returns (matches the deploy gate)."""
    daily = {
        s: _daily(_net(s, df, params, fee_bps, slip, fund, iv_overlay)) for s, df in data.items()
    }
    return pd.DataFrame(daily).dropna(how="any").mean(axis=1)


def _holdout_sharpe(book: pd.Series, months: int = 12) -> float:
    start = book.index[-1] - pd.Timedelta(days=int(months * 30.44))
    w = book[book.index >= start]
    return annualised_sharpe(w[w != 0].to_numpy(), 365)


def _maxdd(book: pd.Series) -> float:
    eq = (1.0 + book).cumprod()
    return float(((eq - eq.cummax()) / eq.cummax()).min())


def evaluate(
    data, params, base_daily, fee_bps, slip, fund, n_boot, folds, iv_overlay="none"
) -> dict:
    book = _book_daily(data, params, fee_bps, slip, fund, iv_overlay)
    rep = significance_report(book.to_numpy(), 365, n_boot=n_boot)
    gate_book_pass = (rep["nw_p"] < 0.05) and (rep["boot_ci_low"] > 0)
    sol = (
        sol_fold_verdict(data[SOL], params, fee_bps, slip, fund, folds)
        if SOL in data
        else {"verdict": "INSUFFICIENT", "t": None}
    )
    fold_pass = sol.get("verdict") == "PASS"

    # paired incremental test: variant minus baseline, on the common daily grid
    paired = (book - base_daily).dropna()
    inc = significance_report(paired.to_numpy(), 365, n_boot=n_boot, label="incremental")
    adds_value = (inc["nw_p"] < 0.05) and (inc["mean_per_period"] > 0)

    return {
        "sharpe": rep["sharpe_ann"],
        "nw_p": rep["nw_p"],
        "ci_low": rep["boot_ci_low"],
        "ci_high": rep["boot_ci_high"],
        "maxdd": _maxdd(book),
        "oos_sharpe": _holdout_sharpe(book),
        "sol_t": sol.get("t"),
        "gate_pass": bool(gate_book_pass and fold_pass),
        "inc_mean_bp": inc["mean_per_period"] * 1e4,
        "inc_t": inc["nw_t"],
        "inc_p": inc["nw_p"],
        "adds_value": adds_value,
        "keep": bool(gate_book_pass and fold_pass and adds_value),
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
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()

    data = load_multiple_csv(args.dir, args.symbols, args.timeframe)
    if SOL not in data or len(data) < 2:
        print("Need the 3 majors (incl. SOL) in data/cache.")
        return 1

    fee, slip, fund = args.fee_bps, args.slippage_bps, args.funding_bps
    base_daily = _book_daily(data, DEPLOY, fee, slip, fund)
    base = evaluate(data, DEPLOY, base_daily, fee, slip, fund, args.n_boot, args.folds)

    print(
        f"\nTSMOM SIGNAL-ENHANCEMENT EVALUATION — baseline lb=720, daily rebalance, "
        f"lev 1.0, funding {fund} bp/8h, {len(base_daily)} daily obs\n" + "=" * 116
    )
    hdr = (
        f"  {'variant':<26} {'Sharpe':>7} {'HACp':>6} {'95%CI':>15} "
        f"{'maxDD':>7} {'OOS Sh':>7} {'SOLt':>5} {'gate':>5} "
        f"{'+bp/d':>7} {'incT':>6} {'incP':>6} {'verdict':>9}"
    )
    print(hdr + "\n" + "-" * 116)

    def row(label, r, is_base=False):
        ci = f"[{r['ci_low']:+.2f},{r['ci_high']:+.2f}]"
        verdict = "BASELINE" if is_base else ("KEEP" if r["keep"] else "refuted")
        gate = "PASS" if r["gate_pass"] else "fail"
        inc = "  —    " if is_base else f"{r['inc_mean_bp']:>+6.2f}"
        inct = "  —  " if is_base else f"{r['inc_t']:>+5.2f}"
        incp = "  —  " if is_base else f"{r['inc_p']:>5.3f}"
        print(
            f"  {label:<26} {r['sharpe']:>+7.2f} {r['nw_p']:>6.3f} {ci:>15} "
            f"{r['maxdd']*100:>+6.1f}% {r['oos_sharpe']:>+7.2f} "
            f"{(r['sol_t'] or 0):>5.2f} {gate:>5} {inc:>7} {inct:>6} {incp:>6} "
            f"{verdict:>9}"
        )

    row("baseline (deploy)", base, is_base=True)

    kept = []
    for label, p in _variants().items():
        r = evaluate(data, p, base_daily, fee, slip, fund, args.n_boot, args.folds)
        row(label, r)
        if r["keep"]:
            kept.append(label)

    # regime-conditional via the DVOL overlay (BTC/ETH legs only; SOL passthrough)
    for mode in ("derisk", "tilt"):
        try:
            book = _book_daily(data, DEPLOY, fee, slip, fund, iv_overlay=mode)
            r = evaluate(
                data, DEPLOY, base_daily, fee, slip, fund, args.n_boot, args.folds, iv_overlay=mode
            )
            row(f"regime IV ({mode})", r)
            if r["keep"]:
                kept.append(f"regime IV ({mode})")
        except FileNotFoundError:
            print(f"  regime IV ({mode}): DVOL data not found, skipped")

    print("=" * 116)
    print(
        "KEEP rule: variant clears the deploy gate (book HAC p<0.05 & boot CI>0 & "
        "SOL fold |t|>=2)\n           AND the paired incremental series "
        "(variant - baseline) is HAC-significant & positive."
    )
    print(
        f"\nKEPT: {kept if kept else 'NONE — no enhancement adds significant value over the baseline'}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
