#!/usr/bin/env python3
"""
Predictive-power research for the new alternative-data signals (IV / funding /
on-chain) against forward crypto returns.

The discipline mirrors the TSMOM validation: every claim that a signal "predicts"
returns must survive a Newey-West (HAC) t-test on the predictive-regression slope
— not a naive IID correlation, which over-states significance when both the
signal and returns are serially correlated (they always are here).

Methodology (all causal / leak-free):
  * Work at DAILY frequency — the binding resolution of the on-chain feed and the
    cadence of the deployable TSMOM config (daily rebalance). Hourly close is
    resampled to a daily close (last print, 00:00 UTC).
  * The outcome is the *next-day* close-to-close return  r_{t+1}.
  * Each raw signal is turned into causal features using only past data:
        level   : the signal itself (e.g. DVOL, funding, MVRV)
        z       : expanding z-score (mean/std of all data up to and incl. t)
        chg     : 1-day change
        zchg    : expanding z-score of the 1-day change
    plus signal-specific features (vol-of-vol for DVOL, etc.). Expanding moments
    use only the past, so a feature value at t never peeks at t+1.
  * For each feature we report the HAC slope t-stat / p-value of
        r_{t+1} = a + b * feature_t + e
    and the quintile spread (mean r_{t+1} in the top vs bottom feature quintile)
    as an economically-legible cross-check.

`research_asset()` returns a list of per-feature result dicts; the CLI prints a
ranked table per asset. A feature is flagged PREDICTIVE only at HAC p < 0.05.
"""

from __future__ import annotations
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from analysis.significance import newey_west_se_slope

# ── feature construction (causal) ────────────────────────────────────────────


def expanding_z(s: pd.Series, min_periods: int = 60) -> pd.Series:
    """Expanding z-score using only past+present data (no look-ahead)."""
    mean = s.expanding(min_periods=min_periods).mean()
    std = s.expanding(min_periods=min_periods).std(ddof=0)
    return (s - mean) / std.replace(0.0, np.nan)


def make_features(sig: pd.Series, vov_window: int = 14) -> dict[str, pd.Series]:
    """Standard causal feature set for any daily signal series."""
    feats = {
        "level": sig,
        "z": expanding_z(sig),
        "chg": sig.diff(),
        "zchg": expanding_z(sig.diff()),
        # vol-of-vol style: rolling std of the signal's own daily change,
        # z-scored. For DVOL this is the VVIX analog; harmless for others.
        "vov": expanding_z(sig.diff().rolling(vov_window).std(ddof=0)),
    }
    return feats


# ── data assembly ────────────────────────────────────────────────────────────


def daily_close(df: pd.DataFrame) -> pd.Series:
    """Resample an hourly OHLCV frame to a daily close (00:00 UTC label)."""
    return df["close"].astype(float).resample("1D").last().dropna()


def quintile_spread(feat: pd.Series, fwd: pd.Series) -> float:
    """Mean next-day return in the top feature quintile minus the bottom — a
    model-free read of monotone predictive content (in bps/day)."""
    d = pd.concat([feat, fwd], axis=1, sort=False).dropna()
    if len(d) < 50:
        return float("nan")
    d.columns = ["f", "r"]
    try:
        q = pd.qcut(d["f"].rank(method="first"), 5, labels=False)
    except ValueError:
        return float("nan")
    top = d["r"][q == 4].mean()
    bot = d["r"][q == 0].mean()
    return float((top - bot) * 1e4)  # bps


def research_signal(name: str, sig: pd.Series, fwd: pd.Series, vov_window: int = 14) -> list[dict]:
    """Run the HAC predictive-regression battery for one raw signal series."""
    out = []
    for feat_name, feat in make_features(sig, vov_window).items():
        d = pd.concat([feat.rename("f"), fwd.rename("r")], axis=1, sort=False).dropna()
        if len(d) < 100:
            continue
        reg = newey_west_se_slope(d["f"].to_numpy(), d["r"].to_numpy())
        out.append(
            {
                "signal": name,
                "feature": feat_name,
                "n": reg["n"],
                "slope_t": round(reg["t"], 2),
                "p": round(reg["p"], 4),
                "r2": round(reg["r2"], 5),
                "q_spread_bps": round(quintile_spread(feat, fwd), 1),
                "predictive": reg["p"] < 0.05,
            }
        )
    return out


def assemble_signals(asset: str, cache: Path) -> dict[str, pd.Series]:
    """Load every available alt-data signal for an asset as a daily series.
    Missing sources are skipped silently so the study runs on whatever is on
    disk. Returns {signal_name: daily series}."""
    from data.download_dvol import load_dvol_csv
    from data.download_funding_history import load_funding_full
    from data.download_onchain import load_onchain_csv

    base = asset.upper()
    sigs: dict[str, pd.Series] = {}

    # IV — Deribit DVOL (BTC/ETH only). Daily close of the index.
    try:
        dvol = load_dvol_csv(base, "1h")["dvol_close"].resample("1D").last()
        sigs["dvol"] = dvol.dropna()
    except FileNotFoundError:
        pass

    # Funding — signed per-interval rate, summed to a DAILY funding (3 settles/day).
    # Positive = crowded long. Daily sum is the day's total cost-of-carry signal.
    try:
        f = load_funding_full(base)
        sigs["funding"] = f.resample("1D").sum().dropna()
    except FileNotFoundError:
        pass

    # On-chain — MVRV and net exchange flow (Coin Metrics community).
    # CRITICAL no-look-ahead lag: a daily on-chain metric for UTC-day D aggregates
    # the whole of day D and is only finalised at ~(D+1) 00:00 — i.e. *after* the
    # end-of-day-D decision point the DVOL/funding signals use. We therefore lag
    # the on-chain series by one day (shift(1)) so day D's decision uses only the
    # metric for day D-1, which is unambiguously known. Conservative by design.
    try:
        oc = load_onchain_csv(asset.lower())
        if "mvrv" in oc:
            sigs["mvrv"] = oc["mvrv"].dropna().shift(1).dropna()
        if "net_flow" in oc:
            # positive net_flow = net INFLOW to exchanges (classic sell-pressure
            # proxy). The causal z-score in make_features handles the scaling of
            # the huge non-stationary native-unit values.
            sigs["net_flow"] = oc["net_flow"].dropna().shift(1).dropna()
    except FileNotFoundError:
        pass

    return sigs


def research_asset(
    asset: str, ohlcv: pd.DataFrame, cache: Path, horizon_days: int = 1
) -> list[dict]:
    """Full predictive battery for one asset across all available signals."""
    close = daily_close(ohlcv)
    fwd = (close.shift(-horizon_days) / close - 1.0).dropna()
    sigs = assemble_signals(asset, cache)
    rows: list[dict] = []
    for name, sig in sigs.items():
        # Align signal to the daily return grid (UTC midnight).
        sig_d = sig.copy()
        sig_d.index = sig_d.index.tz_convert("UTC").normalize()
        sig_d = sig_d[~sig_d.index.duplicated(keep="last")]
        rows.extend(research_signal(name, sig_d, fwd))
    return rows


def main():
    import argparse
    from config.settings import TIMEFRAME
    from data.csv_loader import load_multiple_csv

    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/cache")
    ap.add_argument("--assets", nargs="+", default=["BTC", "ETH"])
    ap.add_argument("--timeframe", default=TIMEFRAME)
    args = ap.parse_args()

    cache = Path(args.dir)
    symbols = [f"{a}_USDT_USDT" for a in args.assets]
    data = load_multiple_csv(args.dir, symbols, args.timeframe)

    print("\nALT-DATA PREDICTIVE RESEARCH — next-day return, HAC slope t-test")
    print("=" * 84)
    for a in args.assets:
        sym = f"{a}_USDT_USDT"
        if sym not in data:
            print(f"\n{a}: no OHLCV in cache — skipped")
            continue
        rows = research_asset(a, data[sym], cache)
        rows.sort(key=lambda r: abs(r["slope_t"]), reverse=True)
        print(f"\n### {a}  ({len(rows)} features tested)")
        print(
            f"{'signal':<10}{'feature':<8}{'n':>6}{'t':>8}{'p':>9}"
            f"{'r2':>9}{'q_spread':>11}  flag"
        )
        for r in rows:
            flag = "** PREDICTIVE" if r["predictive"] else ""
            print(
                f"{r['signal']:<10}{r['feature']:<8}{r['n']:>6}"
                f"{r['slope_t']:>8.2f}{r['p']:>9.4f}{r['r2']:>9.5f}"
                f"{r['q_spread_bps']:>10.1f}b  {flag}"
            )
    print("\n" + "=" * 84)
    print(
        "PREDICTIVE = HAC two-sided p < 0.05. q_spread = top-minus-bottom "
        "quintile mean next-day return (bps)."
    )


if __name__ == "__main__":
    main()
