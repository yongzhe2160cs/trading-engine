#!/usr/bin/env python3
"""
DVOL implied-vol overlay vs baseline TSMOM — does the one signal with genuine
predictive power (analysis.signal_research) actually IMPROVE the deployable book?

A signal passing a HAC predictive test in isolation is necessary but not
sufficient; the operational question is whether folding it into the locked TSMOM
config (lb=720, daily rebalance, lev cap 1.0, 3 majors) lifts the book net of
costs — full-sample AND on a recent pseudo-live holdout, judged by the same
return-level significance the deploy gate uses. DVOL exists only for BTC & ETH
(no SOL options), so the overlay touches 2 of the 3 legs; SOL passes through
untouched.

Reports, for each overlay mode (none / derisk / tilt):
  * full-period 3-major book Sharpe, return, maxDD, HAC p, bootstrap Sharpe CI
  * the most-recent-12-months holdout Sharpe & return
so the improvement (or lack of it) is unambiguous and OOS-checked.

Run: python3 run_iv_overlay_compare.py --dir data/cache
"""

from __future__ import annotations
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd

from config.settings import TIMEFRAME, TAKER_FEE_BPS, SLIPPAGE_BPS, FUNDING_BPS
from data.csv_loader import load_multiple_csv
from data.download_dvol import load_dvol_csv
from strategy.tsmom import TsmomParams, tsmom_net_returns
from strategy.iv_overlay import tsmom_net_returns_iv
from analysis.significance import significance_report, annualised_sharpe

MAJORS = ["BTC_USDT_USDT", "ETH_USDT_USDT", "SOL_USDT_USDT"]
DVOL_FOR = {"BTC_USDT_USDT": "BTC", "ETH_USDT_USDT": "ETH"}  # SOL has no DVOL
DEPLOY = TsmomParams(lookback=720, vol_window=336, target_vol=0.20, max_leverage=1.0, rebalance=24)


def load_dvols():
    out = {}
    for sym, cur in DVOL_FOR.items():
        try:
            out[sym] = load_dvol_csv(cur, "1h")["dvol_close"]
        except FileNotFoundError:
            print(f"  [warn] no DVOL for {cur} — {sym} leg runs baseline")
    return out


def book_returns(data, dvols, mode, strength, tilt_strength, fee_bps, slippage_bps, funding_bps):
    """Equal-capital 3-major book net returns under an overlay mode. Legs with a
    DVOL series get the overlay; legs without (SOL) always run baseline."""
    nets = {}
    for s, df in data.items():
        if mode != "none" and s in dvols:
            nets[s] = tsmom_net_returns_iv(
                df,
                dvols[s],
                DEPLOY,
                mode,
                fee_bps,
                slippage_bps,
                funding_bps,
                strength=strength,
                tilt_strength=tilt_strength,
            )
        else:
            nets[s] = tsmom_net_returns(df, DEPLOY, fee_bps, slippage_bps, funding_bps)
    return pd.DataFrame(nets).dropna(how="any").mean(axis=1)


def daily(net):
    return net.resample("1D").apply(lambda r: (1.0 + r).prod() - 1.0)


def stats(book, label, holdout_months, n_boot):
    d = daily(book).dropna()
    rep = significance_report(d.to_numpy(), 365, label=label, n_boot=n_boot)
    start = book.index[-1] - pd.Timedelta(days=int(holdout_months * 30.44))
    w = book[book.index >= start]
    eq = (1.0 + w).cumprod()
    h_ret = float(eq.iloc[-1] - 1.0) if len(eq) else 0.0
    h_sh = annualised_sharpe(w[w != 0].to_numpy(), 24 * 365)
    eqf = (1.0 + book).cumprod()
    full_ret = float(eqf.iloc[-1] - 1.0)
    max_dd = float(((eqf - eqf.cummax()) / eqf.cummax()).min())
    return rep, full_ret, max_dd, h_ret, h_sh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/cache")
    ap.add_argument("--symbols", nargs="+", default=MAJORS)
    ap.add_argument("--timeframe", default=TIMEFRAME)
    ap.add_argument("--strength", type=float, default=0.5, help="derisk strength")
    ap.add_argument("--tilt-strength", type=float, default=0.25)
    ap.add_argument("--holdout-months", type=int, default=12)
    ap.add_argument("--fee_bps", type=float, default=TAKER_FEE_BPS)
    ap.add_argument("--slippage_bps", type=float, default=float(SLIPPAGE_BPS))
    ap.add_argument("--funding_bps", type=float, default=float(FUNDING_BPS))
    ap.add_argument("--n-boot", type=int, default=3000)
    args = ap.parse_args()

    data = load_multiple_csv(args.dir, args.symbols, args.timeframe)
    if len(data) < 2:
        print("Need the majors in data/cache.")
        return 1
    dvols = load_dvols()

    print(
        f"\nDVOL OVERLAY vs BASELINE TSMOM — book={'+'.join(s.split('_')[0] for s in data)}, "
        f"derisk strength={args.strength}, tilt strength={args.tilt_strength}\n"
        f"funding {args.funding_bps} bp/8h, {args.holdout_months}mo holdout\n" + "=" * 100
    )
    print(
        f"  {'mode':<8}{'Sharpe':>7}{'HAC p':>8}{'boot CI':>16}{'full ret':>10}"
        f"{'maxDD':>8}   {'holdout ret':>12}{'hold Sharpe':>12}"
    )
    baseline_sh = None
    for mode in ("none", "derisk", "tilt"):
        book = book_returns(
            data,
            dvols,
            mode,
            args.strength,
            args.tilt_strength,
            args.fee_bps,
            args.slippage_bps,
            args.funding_bps,
        )
        rep, full_ret, max_dd, h_ret, h_sh = stats(book, mode, args.holdout_months, args.n_boot)
        if mode == "none":
            baseline_sh = rep["sharpe_ann"]
        ci = f"[{rep['boot_ci_low']:+.2f},{rep['boot_ci_high']:+.2f}]"
        tag = "" if mode == "none" else f"  (Δsh {rep['sharpe_ann']-baseline_sh:+.2f})"
        print(
            f"  {mode:<8}{rep['sharpe_ann']:>+7.2f}{rep['nw_p']:>8.3f}{ci:>16}"
            f"{full_ret*100:>+9.1f}%{max_dd*100:>+7.1f}%   {h_ret*100:>+11.1f}%"
            f"{h_sh:>+12.2f}{tag}"
        )

    print("=" * 100)
    print(
        "Overlay touches BTC & ETH legs only (SOL has no DVOL index). 'derisk' = "
        "volatility-managed\nexposure (down when implied vol elevated); 'tilt' = "
        "the empirical fear→bounce long bias.\nJudge by whether Sharpe/HAC-p/"
        "holdout improve vs the 'none' baseline — net of costs, OOS."
    )
    return 0


if __name__ == "__main__":
    main()
