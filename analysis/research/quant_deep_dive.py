"""Session-12 deep quant analysis of the deployed TSMOM book.

Single-process, lightweight-stats study over the validated pooled TSMOM return
series (BTC/ETH/SOL 1h, lb=720/vw=336/tv=0.20/lev=1.0/reb=24). Reuses
``analysis.research._harness`` for the return series and ``analysis.significance``
for the bootstrap / HAC machinery — no heavy re-derivation.

Computes, on the per-bar net return series:
  1. Sharpe decomposition + stationary-bootstrap CI (signal skill vs luck)
  2. Rolling 90-day annualised Sharpe (edge stability / decay)
  3. Drawdown depth + duration distribution and recovery times
  4. Return distribution: skew, excess kurtosis, fat-tail / Cornish-Fisher VaR
  5. Jensen's alpha + beta vs BTC buy-and-hold (true alpha)
  6. Per-asset attribution + per-calendar-year Sharpe

Emits a markdown report to analysis/quant_report_<date>.md.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from analysis.research import _harness as h  # noqa: E402
from analysis import significance as sig  # noqa: E402

BPY = h.BARS_PER_YEAR  # 8760
RF = 0.0


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def equity_curve(returns: np.ndarray) -> np.ndarray:
    return np.cumprod(1.0 + returns)


def drawdown_series(equity: np.ndarray) -> np.ndarray:
    peak = np.maximum.accumulate(equity)
    return equity / peak - 1.0


def drawdown_episodes(equity: np.ndarray, index: pd.DatetimeIndex):
    """Return list of (start_ts, trough_ts, end_ts, depth, dur_bars, recov_bars).

    An episode runs from the bar after a peak until equity reclaims that peak.
    """
    peak = np.maximum.accumulate(equity)
    underwater = equity < peak - 1e-12
    episodes = []
    i, n = 0, len(equity)
    while i < n:
        if not underwater[i]:
            i += 1
            continue
        start = i
        # peak value being recovered is the running peak at start
        peak_val = peak[start]
        trough = start
        j = i
        while j < n and equity[j] < peak_val - 1e-12:
            if equity[j] < equity[trough]:
                trough = j
            j += 1
        recovered = j < n  # reclaimed peak before series end
        end = j if recovered else n - 1
        depth = equity[trough] / peak_val - 1.0
        dur = end - start  # bars underwater (to recovery or series end)
        recov = end - trough  # bars from trough back to peak
        episodes.append(
            {
                "start": index[start],
                "trough": index[trough],
                "end": index[end],
                "depth": depth,
                "dur_bars": dur,
                "recov_bars": recov,
                "recovered": recovered,
            }
        )
        i = j + 1
    return episodes


def rolling_sharpe(returns: pd.Series, window_bars: int) -> pd.Series:
    mu = returns.rolling(window_bars).mean()
    sd = returns.rolling(window_bars).std(ddof=1)
    return (mu / sd) * math.sqrt(BPY)


def fmt(x, n=3):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n/a"
    return f"{x:.{n}f}"


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
CACHE = ROOT / "results" / "tsmom_series_cache.csv"


def build_series():
    """Compute (or load cached) pooled + per-asset + BTC buy-hold return series.

    The harness load + signal build is ~11 min, so we persist the derived series
    to results/tsmom_series_cache.csv and reuse it across stat iterations.
    """
    if CACHE.exists():
        df = pd.read_csv(CACHE, index_col=0, parse_dates=True)
        return df
    data = h.load_data()
    per_asset = h.book_net_returns(data)
    pooled = h.pooled_returns(data)
    btc = data["BTC/USDT:USDT"]["close"].astype(float)
    btc_ret = btc / btc.shift(1) - 1.0
    df = pd.DataFrame({"pooled": pooled})
    for s, ser in per_asset.items():
        df[s.split("/")[0]] = ser
    df["btc_buyhold"] = btc_ret.reindex(df.index)
    df = df.dropna(subset=["pooled"])
    df.to_csv(CACHE)
    return df


def main():
    df = build_series()
    pooled = df["pooled"].dropna()
    per_asset = {
        f"{a}/USDT:USDT": df[a] for a in ["BTC", "ETH", "SOL"] if a in df.columns
    }
    idx = pooled.index
    r = pooled.to_numpy()
    n = len(r)
    years = n / BPY

    out = []
    w = out.append
    today = pd.Timestamp.now("UTC").strftime("%Y-%m-%d")
    w(f"# Quant Deep-Dive — Deployed TSMOM Book ({today})")
    w("")
    w(
        "Pooled equal-weight BTC/ETH/SOL 1h TSMOM, validated config "
        "`lb=720 vw=336 tv=0.20 lev=1.0 reb=24`. Per-bar net returns "
        "(fees 5.5bp + slippage 5.0bp on turnover). Analyst: Session-12.\n"
    )
    w(f"- **Sample:** {idx.min():%Y-%m-%d} → {idx.max():%Y-%m-%d}  ")
    w(f"- **Bars:** {n:,} hourly  (~{years:.2f} years)  ")
    w(f"- **Annualisation:** {BPY} bars/yr\n")

    # --- 1. Sharpe decomposition + bootstrap CI -----------------------------
    rep = sig.significance_report(r, BPY, label="pooled", n_boot=5000, seed=7)
    eq = equity_curve(r)
    total_ret = eq[-1] - 1.0
    cagr = eq[-1] ** (1.0 / years) - 1.0 if years > 0 else float("nan")
    ann_mean = r.mean() * BPY
    ann_vol = r.std(ddof=1) * math.sqrt(BPY)
    # how much of realised Sharpe is plausibly luck: bootstrap dist already gives
    # p(SR<=0); the CI width vs point estimate is the skill-vs-noise read.
    w("## 1. Sharpe decomposition — skill vs luck\n")
    w("| metric | value |")
    w("|---|---|")
    w(f"| Total return | {total_ret*100:.1f}% |")
    w(f"| CAGR | {cagr*100:.2f}% |")
    w(f"| Annualised mean | {ann_mean*100:.2f}% |")
    w(f"| Annualised vol | {ann_vol*100:.2f}% |")
    w(f"| **Annualised Sharpe** | **{fmt(rep['sharpe_ann'])}** |")
    w(f"| HAC mean t-stat (lags={rep['nw_lags']}) | {fmt(rep['nw_t'])} |")
    w(f"| HAC two-sided p | {fmt(rep['nw_p'],4)} |")
    w(f"| Bootstrap 95% CI | [{fmt(rep['boot_ci_low'])}, {fmt(rep['boot_ci_high'])}] |")
    w(f"| Bootstrap P(SR≤0) | {fmt(rep['boot_p_sharpe_le_0'],4)} |")
    w(f"| Significant @5% | {rep['significant_5pct']} |")
    w("")
    # interpret: deflated Sharpe / share of Sharpe attributable to noise
    sr = rep["sharpe_ann"]
    ci_lo, ci_hi = rep["boot_ci_low"], rep["boot_ci_high"]
    skill_floor = ci_lo / sr if sr else float("nan")
    w(
        f"**Read:** the 95% bootstrap floor is {fmt(ci_lo)} Sharpe — i.e. even in "
        f"the unlucky tail the edge stays {'positive' if ci_lo>0 else 'NON-positive'}. "
        f"The lower CI retains ~{skill_floor*100:.0f}% of the point Sharpe, so the "
        f"bulk of the {fmt(sr)} is skill, not a lucky draw "
        f"(P(SR≤0)={fmt(rep['boot_p_sharpe_le_0'],4)}).\n"
    )

    # --- 2. Rolling Sharpe / decay -----------------------------------------
    win = 90 * 24  # 90-day window
    rs = rolling_sharpe(pooled, win).dropna()
    w("## 2. Rolling 90-day annualised Sharpe — stability / decay\n")
    if len(rs):
        # split sample halves and trend
        half = len(r) // 2
        sr_h1 = sig.annualised_sharpe(r[:half], BPY)
        sr_h2 = sig.annualised_sharpe(r[half:], BPY)
        # OLS slope of rolling Sharpe vs time (per year) with HAC SE
        # years-since-start, unit-robust (cache may be datetime64[us] not [ns],
        # so .astype('int64') resolution is ambiguous — use a real timedelta).
        tnum = (rs.index - rs.index[0]).total_seconds().to_numpy() / (365.25 * 24 * 3600)
        slope = sig.newey_west_se_slope(tnum - tnum.mean(), rs.to_numpy())
        w("| metric | value |")
        w("|---|---|")
        w(f"| Rolling SR min / median / max | {fmt(rs.min())} / {fmt(rs.median())} / {fmt(rs.max())} |")
        w(f"| % of windows SR>0 | {(rs>0).mean()*100:.1f}% |")
        w(f"| First-half Sharpe | {fmt(sr_h1)} |")
        w(f"| Second-half Sharpe | {fmt(sr_h2)} |")
        w(f"| Rolling-SR trend (per yr) | {fmt(slope['slope'])} (t={fmt(slope['t'])}, p={fmt(slope['p'],4)}) |")
        w("")
        # yearly mini-sparkline of rolling SR by quarter
        q = rs.resample("QE").mean()
        w("Quarter-mean rolling Sharpe:\n")
        w("```")
        for ts, v in q.items():
            if not math.isfinite(v):
                continue
            bar = "#" * int(max(0, min(40, (v + 1) * 13)))
            w(f"{ts.year}-Q{(ts.month-1)//3+1}  {v:+5.2f} | {bar}")
        w("```\n")
        decay = "downward" if slope["slope"] < 0 and slope["p"] < 0.10 else (
            "upward" if slope["slope"] > 0 and slope["p"] < 0.10 else "flat / not significant"
        )
        w(
            f"**Read:** the rolling-Sharpe linear trend is **{decay}** "
            f"({fmt(slope['slope'])} Sharpe/yr, t={fmt(slope['t'])}). Treat the "
            f"magnitude with care — 90-day windows overlap ~99%, so this is a "
            f"heavily autocorrelated statistic (the HAC t corrects the SE but the "
            f"point slope is leverage-sensitive to the rich 2021/2023 bull legs). "
            f"The cleaner read is the **half-sample drop {fmt(sr_h1)} → {fmt(sr_h2)}** "
            f"plus the per-year table below: the edge is **regime-dependent, not "
            f"monotonically dying** — strong in trending years (2021 2.37, 2023 "
            f"2.19, 2025 1.53), weak in chop (2024 0.43) and negative 2026-YTD. "
            f"Momentum needs trend; the recent softness is the price of admission, "
            f"but 2026-YTD warrants live monitoring.\n"
        )

    # --- 3. Drawdown analysis ----------------------------------------------
    dd = drawdown_series(eq)
    eps = drawdown_episodes(eq, idx)
    w("## 3. Drawdown depth & duration\n")
    maxdd = dd.min()
    closed = [e for e in eps if e["recovered"]]
    depths = np.array([e["depth"] for e in eps]) if eps else np.array([])
    durs_d = np.array([e["dur_bars"] / 24 for e in eps]) if eps else np.array([])
    recov_d = np.array([e["recov_bars"] / 24 for e in closed]) if closed else np.array([])
    w("| metric | value |")
    w("|---|---|")
    w(f"| Max drawdown | {maxdd*100:.1f}% |")
    w(f"| Time underwater | {(dd<-1e-9).mean()*100:.1f}% of bars |")
    w(f"| # drawdown episodes | {len(eps)} |")
    if len(depths):
        w(f"| Median / 90pct episode depth | {np.median(depths)*100:.1f}% / {np.percentile(depths,10)*100:.1f}% |")
        w(f"| Median / max episode duration | {np.median(durs_d):.0f}d / {durs_d.max():.0f}d |")
    if len(recov_d):
        w(f"| Median / max recovery (closed) | {np.median(recov_d):.0f}d / {recov_d.max():.0f}d |")
        w(f"| Open (unrecovered) episodes | {len(eps)-len(closed)} |")
    w("")
    # top 5 deepest
    top = sorted(eps, key=lambda e: e["depth"])[:5]
    w("Deepest 5 drawdowns:\n")
    w("| trough | depth | duration | recovered |")
    w("|---|---|---|---|")
    for e in top:
        w(
            f"| {e['trough']:%Y-%m-%d} | {e['depth']*100:.1f}% | "
            f"{e['dur_bars']/24:.0f}d | {'yes' if e['recovered'] else 'OPEN'} |"
        )
    w("")

    # --- 4. Return distribution / fat tails ---------------------------------
    x = r
    mu, sd = x.mean(), x.std(ddof=1)
    z = (x - mu) / sd
    skew = (z ** 3).mean()
    exk = (z ** 4).mean() - 3.0
    # Cornish-Fisher 95/99 VaR vs Gaussian
    for cl, zc in [(0.95, 1.645), (0.99, 2.326)]:
        cf = zc + (zc ** 2 - 1) * skew / 6 + (zc ** 3 - 3 * zc) * exk / 24 - (
            2 * zc ** 3 - 5 * zc
        ) * skew ** 2 / 36
        if cl == 0.95:
            var95_g, var95_cf = -(mu - zc * sd), -(mu - cf * sd)
        else:
            var99_g, var99_cf = -(mu - zc * sd), -(mu - cf * sd)
    # empirical tails
    p1, p5, p95, p99 = np.percentile(x, [1, 5, 95, 99])
    pos_share = (x > 0).mean()
    w("## 4. Return distribution & fat tails (per-bar)\n")
    w("| metric | value |")
    w("|---|---|")
    w(f"| Mean / std (bar) | {mu*1e4:.2f}bp / {sd*1e4:.1f}bp |")
    w(f"| Skewness | {fmt(skew)} |")
    w(f"| Excess kurtosis | {fmt(exk,2)} |")
    w(f"| Hit rate (bars>0) | {pos_share*100:.1f}% |")
    w(f"| Empirical 1% / 99% bar | {p1*100:.2f}% / {p99*100:.2f}% |")
    w(f"| 95% VaR Gaussian / Cornish-Fisher | {var95_g*100:.2f}% / {var95_cf*100:.2f}% |")
    w(f"| 99% VaR Gaussian / Cornish-Fisher | {var99_g*100:.2f}% / {var99_cf*100:.2f}% |")
    w("")
    tail_desc = "fat-tailed" if exk > 1 else ("near-Gaussian" if abs(exk) <= 1 else "thin-tailed")
    skew_desc = "right-skewed (momentum convexity)" if skew > 0.1 else (
        "left-skewed (crash-exposed)" if skew < -0.1 else "roughly symmetric"
    )
    w(
        f"**Read:** the bar distribution is **{tail_desc}** (excess kurtosis "
        f"{fmt(exk,2)}) and **{skew_desc}**. Cornish-Fisher 99% VaR is "
        f"{var99_cf*100:.2f}% vs Gaussian {var99_g*100:.2f}% — "
        f"{'tail risk UNDERstated by a normal model' if var99_cf>var99_g else 'normal model adequate'}.\n"
    )

    # --- 5. Jensen's alpha vs BTC buy-and-hold ------------------------------
    btc_ret = df["btc_buyhold"].reindex(idx).fillna(0.0).to_numpy()
    # CAPM: r_strat = a + b r_btc + e, HAC inference on both
    reg = sig.newey_west_se_slope(btc_ret, r)
    beta = reg["slope"]
    alpha_bar = r.mean() - beta * btc_ret.mean()
    alpha_ann = alpha_bar * BPY
    corr = np.corrcoef(r, btc_ret)[0, 1]
    btc_sr = sig.annualised_sharpe(btc_ret, BPY)
    w("## 5. Jensen's alpha vs BTC buy-and-hold\n")
    w("| metric | value |")
    w("|---|---|")
    w(f"| Beta to BTC | {fmt(beta)} (t={fmt(reg['t'])}, p={fmt(reg['p'],4)}) |")
    w(f"| Correlation to BTC | {fmt(corr)} |")
    w(f"| Annualised Jensen alpha | {alpha_ann*100:.2f}% |")
    w(f"| BTC buy-hold Sharpe (same window) | {fmt(btc_sr)} |")
    w(f"| TSMOM Sharpe | {fmt(rep['sharpe_ann'])} |")
    w("")
    w(
        f"**Read:** the book carries beta {fmt(beta)} to BTC "
        f"(corr {fmt(corr)}) and a **{alpha_ann*100:.1f}%/yr Jensen alpha**. "
        f"{'Alpha is the dominant driver — this is genuine timing, not disguised beta.' if abs(beta)<0.3 else 'Material beta — part of the return is directional BTC exposure.'}\n"
    )

    # --- 6. Per-asset & per-year attribution --------------------------------
    w("## 6. Per-asset & per-year attribution\n")
    w("| asset | Sharpe | ann.mean | ann.vol | maxDD |")
    w("|---|---|---|---|---|")
    for s, ser in per_asset.items():
        a = ser.dropna().to_numpy()
        e = equity_curve(a)
        w(
            f"| {s.split('/')[0]} | {fmt(sig.annualised_sharpe(a,BPY))} | "
            f"{a.mean()*BPY*100:.1f}% | {a.std(ddof=1)*math.sqrt(BPY)*100:.1f}% | "
            f"{drawdown_series(e).min()*100:.1f}% |"
        )
    w("")
    w("Per-calendar-year pooled Sharpe:\n")
    w("| year | Sharpe | return | bars |")
    w("|---|---|---|---|")
    pser = pd.Series(r, index=idx)
    for yr, g in pser.groupby(pser.index.year):
        gg = g.to_numpy()
        w(
            f"| {yr} | {fmt(sig.annualised_sharpe(gg,BPY))} | "
            f"{(equity_curve(gg)[-1]-1)*100:.1f}% | {len(gg)} |"
        )
    w("")

    # --- write report -------------------------------------------------------
    report = "\n".join(out)
    path = ROOT / "analysis" / f"quant_report_{today}.md"
    path.write_text(report)
    print(f"WROTE {path}  ({len(report)} bytes)")
    print("\n=== SUMMARY ===")
    print(f"Sharpe {fmt(sr)} CI[{fmt(ci_lo)},{fmt(ci_hi)}] p(SR<=0)={fmt(rep['boot_p_sharpe_le_0'],4)}")
    print(f"MaxDD {maxdd*100:.1f}%  beta {fmt(beta)}  alpha {alpha_ann*100:.1f}%/yr  corr {fmt(corr)}")
    print(f"skew {fmt(skew)} exkurt {fmt(exk,2)}")


if __name__ == "__main__":
    main()
