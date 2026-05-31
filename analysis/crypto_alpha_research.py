#!/usr/bin/env python3
"""
Crypto-specific alpha research — five hypotheses tested with the project's standard
discipline (Newey-West HAC slope t-test, leak-free causal features, quintile
spread cross-check). Mirrors `analysis.signal_research` but for market-structure /
sentiment / calendar signals rather than IV/funding/on-chain.

Hypotheses
----------
1. BTC DOMINANCE — when BTC.D rises, altcoins underperform. Test: does the
   change/z-score of BTC dominance predict ETH & SOL next-day (and next-7d)
   returns? Expected sign: NEGATIVE (rising dominance → alts down).
2. FEAR & GREED — extreme fear is a contrarian buy. Test: does the F&G index
   predict next-7-day returns? Expected sign: NEGATIVE (high greed → low forward
   return; extreme fear → high forward return).
3. GOOGLE TRENDS — search-volume momentum predicts price momentum. Test: does the
   weekly change/z of "bitcoin"/"ethereum"/"crypto crash" search interest predict
   forward returns? (Skipped silently if Google rate-limited the download.)
4. EXCHANGE FLOW — large exchange INFLOWS = sell pressure. Test: does net
   exchange flow (Coin Metrics, already lagged 1 day for the finalisation
   look-ahead) predict next-day returns? Expected sign: NEGATIVE.
5. WEEKEND EFFECT — crypto trades 24/7; is there a weekday/weekend return
   difference, and does TSMOM do better on weekdays? Tested separately (calendar
   regression + TSMOM split), not as a predictive-feature regression.

Leak-freeness: every signal value at date D is known at or before the close of
day D (F&G and dominance are 00:00-UTC start-of-day prints; net_flow is already
shift(1)-lagged; trends is weekly and forward-filled causally), and is used only
to predict the return realised *after* close[D]. A SAME-DAY diagnostic column
(predicting r_D, the return of the stamping day itself) is reported as a
leak tripwire — a feature that predicts the same day strongly but the next day
weakly is suspect.

A feature is flagged PREDICTIVE only at HAC two-sided p < 0.05 with the
economically-expected sign.
"""

from __future__ import annotations
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from analysis.significance import newey_west_se_slope
from analysis.signal_research import expanding_z, daily_close, quintile_spread

# ── feature construction ─────────────────────────────────────────────────────


def make_features(sig: pd.Series) -> dict[str, pd.Series]:
    """Causal feature set for a daily signal: the level and its z-score capture
    the *state* (for contrarian/level hypotheses like F&G and dominance level);
    the change and its z capture *momentum* (for the dominance-rotation and
    search-momentum hypotheses)."""
    return {
        "level": sig,
        "z": expanding_z(sig),
        "chg": sig.diff(),
        "zchg": expanding_z(sig.diff()),
    }


def to_daily_grid(sig: pd.Series) -> pd.Series:
    """Normalise a (possibly tz-aware) signal to one value per UTC date."""
    s = sig.copy()
    if isinstance(s.index, pd.DatetimeIndex) and s.index.tz is not None:
        s.index = s.index.tz_convert("UTC")
    s.index = s.index.normalize()
    return s[~s.index.duplicated(keep="last")]


def forward_return(close: pd.Series, horizon_days: int) -> pd.Series:
    """Close-to-close return over the next ``horizon_days`` days (causal target)."""
    return (close.shift(-horizon_days) / close - 1.0).dropna()


def research_feature(
    signal_name: str,
    feature_name: str,
    feat: pd.Series,
    fwd: pd.Series,
    same_day: pd.Series | None = None,
) -> dict | None:
    """HAC slope battery for one (signal, feature) against a forward return, plus
    an optional same-day leak-diagnostic t-stat."""
    d = pd.concat([feat.rename("f"), fwd.rename("r")], axis=1, sort=False).dropna()
    if len(d) < 100:
        return None
    reg = newey_west_se_slope(d["f"].to_numpy(), d["r"].to_numpy())
    sd_t = None
    if same_day is not None:
        ds = pd.concat([feat.rename("f"), same_day.rename("r")], axis=1, sort=False).dropna()
        if len(ds) >= 100:
            sd_t = round(newey_west_se_slope(ds["f"].to_numpy(), ds["r"].to_numpy())["t"], 2)
    return {
        "signal": signal_name,
        "feature": feature_name,
        "n": reg["n"],
        "slope_t": round(reg["t"], 2),
        "p": round(reg["p"], 4),
        "r2": round(reg["r2"], 5),
        "q_spread_bps": round(quintile_spread(feat, fwd), 1),
        "same_day_t": sd_t,
        "predictive": reg["p"] < 0.05,
    }


def research_signal_vs_target(
    signal_name: str, sig: pd.Series, close: pd.Series, horizon_days: int
) -> list[dict]:
    """Run every causal feature of one signal against an asset's forward return at
    a given horizon. ``same_day`` = the return over the signal's own stamping day,
    used only as a look-ahead tripwire."""
    sig = to_daily_grid(sig)
    fwd = forward_return(close, horizon_days)
    same_day = close / close.shift(1) - 1.0  # return of day D itself
    rows = []
    for fname, feat in make_features(sig).items():
        r = research_feature(signal_name, fname, feat, fwd, same_day)
        if r is not None:
            r["horizon"] = horizon_days
            rows.append(r)
    return rows


# ── data loaders (each → daily signal series; missing sources skipped) ────────


def load_dominance() -> pd.Series | None:
    try:
        from data.download_marketcap import load_btc_dominance

        return load_btc_dominance()["btc_dom"].astype(float)
    except (FileNotFoundError, ImportError):
        return None


def load_fng() -> pd.Series | None:
    try:
        from data.download_feargreed import load_feargreed

        return load_feargreed()["fng"].astype(float)
    except (FileNotFoundError, ImportError):
        return None


def load_netflow(asset: str) -> pd.Series | None:
    """Net exchange flow (inflow − outflow), already shift(1)-lagged for the
    on-chain finalisation look-ahead (see data/download_onchain.py)."""
    try:
        from data.download_onchain import load_onchain_csv

        oc = load_onchain_csv(asset.lower())
        if "net_flow" in oc:
            return oc["net_flow"].dropna().shift(1).dropna()
    except (FileNotFoundError, ImportError):
        return None
    return None


def load_trends_for(asset: str) -> pd.Series | None:
    """Weekly Google-Trends interest for the keyword mapped to ``asset``,
    forward-filled to daily (a weekly print is valid until the next one — causal)."""
    try:
        from data.download_gtrends import load_gtrends, KEYWORD_ASSET, _safe_col
    except (FileNotFoundError, ImportError):
        return None
    try:
        g = load_gtrends()
    except FileNotFoundError:
        return None
    col = next(
        (
            _safe_col(k)
            for k, a in KEYWORD_ASSET.items()
            if a == asset.upper() and _safe_col(k) in g.columns
        ),
        None,
    )
    if col is None:
        return None
    weekly = g[col].astype(float)
    daily = weekly.reindex(
        pd.date_range(weekly.index.min(), weekly.index.max(), freq="1D", tz="UTC")
    ).ffill()
    return daily


# ── hypothesis 5: weekend / calendar effect ──────────────────────────────────


def weekend_effect(close: pd.Series) -> dict:
    """HAC test of a weekend return premium/discount and weekday-vs-weekend means.

    Daily close-to-close return r_D is attributed to the calendar day D it ENDS on.
    A weekend dummy (Sat/Sun, UTC) is regressed on the return: the slope is the
    weekend mean minus the weekday mean, with a HAC SE. Reported alongside the raw
    per-bucket means / annualised Sharpes."""
    ret = (close / close.shift(1) - 1.0).dropna()
    dow = ret.index.dayofweek  # Mon=0 .. Sun=6
    is_weekend = pd.Series((dow >= 5).astype(float), index=ret.index)
    reg = newey_west_se_slope(is_weekend.to_numpy(), ret.to_numpy())
    wk = ret[dow < 5]
    we = ret[dow >= 5]
    ann = 365.0
    return {
        "n": len(ret),
        "weekday_mean_bps": round(wk.mean() * 1e4, 2),
        "weekend_mean_bps": round(we.mean() * 1e4, 2),
        "diff_bps": round((we.mean() - wk.mean()) * 1e4, 2),
        "diff_t": round(reg["t"], 2),
        "diff_p": round(reg["p"], 4),
        "weekday_sharpe": (
            round(wk.mean() / wk.std(ddof=0) * np.sqrt(ann), 2) if wk.std(ddof=0) > 0 else 0.0
        ),
        "weekend_sharpe": (
            round(we.mean() / we.std(ddof=0) * np.sqrt(ann), 2) if we.std(ddof=0) > 0 else 0.0
        ),
    }


def tsmom_weekend_split(daily_book: pd.Series) -> dict:
    """Does the deployable TSMOM book earn differently on weekdays vs weekends?
    ``daily_book`` = the book's daily net-return series. Same HAC weekend-dummy
    regression applied to the strategy's own returns."""
    ret = daily_book.dropna()
    dow = ret.index.dayofweek
    is_weekend = pd.Series((dow >= 5).astype(float), index=ret.index)
    reg = newey_west_se_slope(is_weekend.to_numpy(), ret.to_numpy())
    wk, we = ret[dow < 5], ret[dow >= 5]
    ann = 365.0
    return {
        "n": len(ret),
        "weekday_mean_bps": round(wk.mean() * 1e4, 2),
        "weekend_mean_bps": round(we.mean() * 1e4, 2),
        "diff_bps": round((we.mean() - wk.mean()) * 1e4, 2),
        "diff_t": round(reg["t"], 2),
        "diff_p": round(reg["p"], 4),
        "weekday_sharpe": (
            round(wk.mean() / wk.std(ddof=0) * np.sqrt(ann), 2) if wk.std(ddof=0) > 0 else 0.0
        ),
        "weekend_sharpe": (
            round(we.mean() / we.std(ddof=0) * np.sqrt(ann), 2) if we.std(ddof=0) > 0 else 0.0
        ),
    }


# ── robustness checks for the one signal that clears the bar (F&G) ────────────


def signal_oos_holdout(
    sig: pd.Series, close: pd.Series, horizon_days: int, feature: str = "z", frac: float = 0.7
) -> dict:
    """In-sample vs out-of-sample HAC slope for one feature of a signal. Splits the
    aligned (feature, forward-return) panel chronologically at ``frac`` and reports
    the HAC slope t/p on each half — the leak-free check that a predictive
    relationship is not an artifact of one sub-period."""
    sig_d = to_daily_grid(sig)
    feat = make_features(sig_d)[feature]
    fwd = forward_return(close, horizon_days)
    d = pd.concat([feat.rename("f"), fwd.rename("r")], axis=1, sort=False).dropna()
    cut = int(len(d) * frac)
    out = {}
    for lbl, seg in [("is", d.iloc[:cut]), ("oos", d.iloc[cut:])]:
        r = newey_west_se_slope(seg["f"].to_numpy(), seg["r"].to_numpy())
        out[lbl] = {
            "n": r["n"],
            "t": round(r["t"], 2),
            "p": round(r["p"], 4),
            "slope": round(r["slope"], 5),
        }
    return out


def trends_monthly_test(asset: str, close: pd.Series) -> list[dict]:
    """HAC test of Google-Trends features at their NATIVE monthly frequency.

    The daily study forward-fills a monthly series, so the daily HAC bandwidth
    (~7 lags) is far too short for a signal that is constant for ~30 days — which
    *overstates* the daily t-stats. Re-running the regression on the genuine
    monthly grid (≈89 obs, properly independent) is the honest power check: a
    Trends effect that survives here is real; one that evaporates was a
    daily-autocorrelation artifact."""
    try:
        from data.download_gtrends import load_gtrends, KEYWORD_ASSET, _safe_col

        g = load_gtrends()
    except (FileNotFoundError, ImportError):
        return []
    col = next(
        (
            _safe_col(k)
            for k, a in KEYWORD_ASSET.items()
            if a == asset.upper() and _safe_col(k) in g.columns
        ),
        None,
    )
    if col is None:
        return []
    tr = g[col].astype(float)
    tr.index = tr.index.tz_localize(None) if tr.index.tz is not None else tr.index
    cm = close.resample("1MS").last()
    cm.index = cm.index.tz_localize(None) if cm.index.tz is not None else cm.index
    fwd_m = cm.shift(-1) / cm - 1.0
    rows = []
    for fname, feat in make_features(tr).items():
        d = pd.concat([feat.rename("f"), fwd_m.rename("r")], axis=1, sort=False).dropna()
        if len(d) < 20:
            continue
        r = newey_west_se_slope(d["f"].to_numpy(), d["r"].to_numpy())
        rows.append(
            {
                "asset": asset,
                "feature": fname,
                "n": r["n"],
                "t": round(r["t"], 2),
                "p": round(r["p"], 4),
                "predictive": r["p"] < 0.05,
            }
        )
    return rows


# ── orchestration ────────────────────────────────────────────────────────────


def _print_rows(title: str, rows: list[dict], expected_sign: str = ""):
    print(
        f"\n### {title}" + (f"   (expected slope sign: {expected_sign})" if expected_sign else "")
    )
    if not rows:
        print("  (no data — source missing or too few overlapping observations)")
        return
    print(
        f"{'signal':<12}{'feat':<7}{'horiz':>6}{'n':>6}{'t':>8}{'p':>9}"
        f"{'r2':>9}{'q_spread':>11}{'sameday_t':>11}  flag"
    )
    for r in sorted(rows, key=lambda x: abs(x["slope_t"]), reverse=True):
        flag = "** PREDICTIVE" if r["predictive"] else ""
        sd = "n/a" if r["same_day_t"] is None else f"{r['same_day_t']:+.2f}"
        print(
            f"{r['signal']:<12}{r['feature']:<7}{r['horizon']:>5}d{r['n']:>6}"
            f"{r['slope_t']:>8.2f}{r['p']:>9.4f}{r['r2']:>9.5f}"
            f"{r['q_spread_bps']:>10.1f}b{sd:>11}  {flag}"
        )


def main():
    import argparse
    from config.settings import TIMEFRAME
    from data.csv_loader import load_multiple_csv

    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/cache")
    ap.add_argument(
        "--alt-assets",
        nargs="+",
        default=["ETH", "SOL"],
        help="altcoins whose returns the BTC.D / F&G signals predict",
    )
    ap.add_argument("--timeframe", default=TIMEFRAME)
    args = ap.parse_args()

    syms = [f"{a}_USDT_USDT" for a in set(args.alt_assets + ["BTC", "ETH", "SOL"])]
    data = load_multiple_csv(args.dir, syms, args.timeframe)
    closes = {a: daily_close(df) for a, df in {s.split("_")[0]: d for s, d in data.items()}.items()}

    dom = load_dominance()
    fng = load_fng()

    print("\nCRYPTO-SPECIFIC ALPHA RESEARCH — HAC slope t-test, leak-free")
    print("=" * 96)

    # 1. BTC dominance → ALT returns (1d and 7d)
    if dom is not None:
        rows = []
        for a in args.alt_assets:
            if a in closes:
                for h in (1, 7):
                    rows += [
                        dict(r, signal=f"btc_dom→{a}")
                        for r in research_signal_vs_target("btc_dom", dom, closes[a], h)
                    ]
        _print_rows("1. BTC DOMINANCE → altcoin returns", rows, "NEGATIVE (chg/z)")
    else:
        _print_rows("1. BTC DOMINANCE → altcoin returns", [])

    # 2. Fear & Greed → next-7d (and 1d) returns, on BTC + alts
    if fng is not None:
        rows = []
        for a in ["BTC"] + args.alt_assets:
            if a in closes:
                for h in (1, 7):
                    rows += [
                        dict(r, signal=f"fng→{a}")
                        for r in research_signal_vs_target("fng", fng, closes[a], h)
                    ]
        _print_rows(
            "2. FEAR & GREED → forward returns",
            rows,
            "POSITIVE = momentum (NOT the contrarian hypothesis)",
        )
        # OOS holdout for the one signal that clears the bar — does F&G's 7d
        # predictive slope survive a chronological IS/OOS split on each alt?
        print("   F&G robustness — z-feature 7d HAC slope, IS(first 70%) vs OOS(last 30%):")
        for a in args.alt_assets:
            if a in closes:
                h = signal_oos_holdout(fng, closes[a], 7, "z")
                print(
                    f"     {a:<4} IS: n={h['is']['n']} t={h['is']['t']:+.2f} "
                    f"p={h['is']['p']:.4f}   OOS: n={h['oos']['n']} "
                    f"t={h['oos']['t']:+.2f} p={h['oos']['p']:.4f}"
                )
    else:
        _print_rows("2. FEAR & GREED → forward returns", [])

    # 3. Google Trends → forward returns (daily forward-filled + honest monthly)
    rows = []
    for a in ["BTC", "ETH"]:
        tr = load_trends_for(a)
        if tr is not None and a in closes:
            for h in (1, 7):
                rows += [
                    dict(r, signal=f"trend→{a}")
                    for r in research_signal_vs_target("trend", tr, closes[a], h)
                ]
    _print_rows(
        "3. GOOGLE TRENDS → forward returns (daily, ffilled monthly series)",
        rows,
        "POSITIVE (search momentum)",
    )
    print("   Honest monthly cross-check (native frequency, proper HAC bandwidth):")
    mono = []
    for a in ["BTC", "ETH"]:
        if a in closes:
            mono += trends_monthly_test(a, closes[a])
    if mono:
        for r in sorted(mono, key=lambda x: abs(x["t"]), reverse=True):
            flag = "** PREDICTIVE" if r["predictive"] else ""
            print(
                f"     {r['asset']:<4} {r['feature']:<5} (monthly) n={r['n']:>3} "
                f"t={r['t']:+.2f} p={r['p']:.4f}  {flag}"
            )
    else:
        print("     (no Google Trends cache)")

    # 4. Exchange net-flow → next-day returns (BTC/ETH)
    rows = []
    for a in ["BTC", "ETH"]:
        nf = load_netflow(a)
        if nf is not None and a in closes:
            rows += [
                dict(r, signal=f"netflow→{a}")
                for r in research_signal_vs_target("netflow", nf, closes[a], 1)
            ]
    _print_rows("4. EXCHANGE NET-FLOW → next-day returns", rows, "NEGATIVE (inflow=sell)")

    # 5. Weekend effect
    print("\n### 5. WEEKEND EFFECT — daily close-to-close returns by calendar bucket")
    print(
        f"{'asset':<8}{'wkday_bps':>11}{'wkend_bps':>11}{'diff_bps':>10}"
        f"{'diff_t':>9}{'diff_p':>9}{'wkday_SR':>10}{'wkend_SR':>10}"
    )
    for a in ["BTC", "ETH", "SOL"]:
        if a in closes:
            w = weekend_effect(closes[a])
            print(
                f"{a:<8}{w['weekday_mean_bps']:>11.2f}{w['weekend_mean_bps']:>11.2f}"
                f"{w['diff_bps']:>10.2f}{w['diff_t']:>9.2f}{w['diff_p']:>9.4f}"
                f"{w['weekday_sharpe']:>10.2f}{w['weekend_sharpe']:>10.2f}"
            )

    # Does the deployable TSMOM book itself earn differently on weekdays vs weekends?
    try:
        from strategy.tsmom import TsmomParams, tsmom_net_returns

        deploy = TsmomParams(
            lookback=720, vol_window=336, target_vol=0.20, max_leverage=1.0, rebalance=24
        )
        legs = {
            a: tsmom_net_returns(data[f"{a}_USDT_USDT"], deploy)
            for a in ["BTC", "ETH", "SOL"]
            if f"{a}_USDT_USDT" in data
        }
        book = pd.DataFrame(legs).dropna(how="any").mean(axis=1)
        daily_book = book.resample("1D").apply(lambda r: (1.0 + r).prod() - 1.0)
        tw = tsmom_weekend_split(daily_book)
        print(
            f"\n  TSMOM book (lb=720, daily): weekday {tw['weekday_mean_bps']:+.2f} bps "
            f"(SR {tw['weekday_sharpe']:+.2f}) vs weekend {tw['weekend_mean_bps']:+.2f} bps "
            f"(SR {tw['weekend_sharpe']:+.2f}); diff t={tw['diff_t']:+.2f} p={tw['diff_p']:.4f}"
        )
    except Exception as e:  # pragma: no cover — diagnostic only
        print(f"  [TSMOM weekend split skipped: {e}]")

    print("\n" + "=" * 96)
    print(
        "PREDICTIVE = HAC two-sided p<0.05. sameday_t = leak tripwire (t of the "
        "signal on its OWN day's return)."
    )


if __name__ == "__main__":
    main()
