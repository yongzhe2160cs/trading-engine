#!/usr/bin/env python3
"""
Stress testing & scenario analysis — how does the deployable TSMOM book behave
through the known crypto crises?

Every other TSMOM validation (folds, return-level significance, the recent
holdout) judges the strategy on aggregate risk-adjusted return. This runner asks
a different, operator-facing question: *when the market actually broke, what did
the strategy do?* For each historical crisis we isolate a [-5d, +20d] window
around the crash anchor and report, for the equal-capital 3-major TSMOM book
running the deployable config:

  * did TSMOM go short in time?  — the per-leg momentum sign through the window:
    when the position first turned short relative to the anchor, the position
    held at the anchor, and the fraction of the window spent short. (Momentum is
    a *lagging* defence: it does not predict the turn, it flips short as the
    trailing return rolls over — so a sharp 2-day crash is taken long, while the
    prolonged bear that follows is shorted. The window shows both.)
  * max drawdown during the event  — strategy vs. an equal-weight buy & hold.
  * recovery time  — days from the strategy's in-window trough back to its
    pre-trough peak (or "not recovered" if it never does inside the window).

Finally a portfolio-level **tail beta**: the correlation (and OLS slope) of the
strategy's daily return to BTC's daily return on the worst 5% of BTC days across
the whole history — the single number for "does this book go down with BTC when
BTC is in free-fall, or does it decouple?"

The crash anchors are real dates; the OHLCV cache (binance.vision mirror) starts
2021-01-01, so the 2020 COVID crash is out of the available history and is
reported as such rather than fabricated.

Run:  python3 stress_test.py --dir data/cache
      python3 stress_test.py --dir data/cache --html results/stress_test_report.html
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import pandas as pd

from config.settings import TIMEFRAME, TAKER_FEE_BPS, SLIPPAGE_BPS, FUNDING_BPS, RESULTS_DIR
from data.csv_loader import load_multiple_csv
from strategy.tsmom import TsmomParams, tsmom_signals, tsmom_net_returns

MAJORS = ["BTC_USDT_USDT", "ETH_USDT_USDT", "SOL_USDT_USDT"]

# The deployable config — same one the holdout / significance gate use:
# lb=720 (30d) momentum, 14d vol window, 20% vol target, leverage cap 1.0,
# daily (24-bar) rebalance. Stress testing uses the LOCKED config, no fitting.
DEPLOY = TsmomParams(lookback=720, vol_window=336, target_vol=0.20, max_leverage=1.0, rebalance=24)

BARS_PER_YEAR = 24 * 365
DAYS_PER_YEAR = 365


@dataclass(frozen=True)
class StressEvent:
    name: str  # human label
    anchor: str  # crash-onset date (UTC), the t=0 of the window
    note: str  # one-line description of the move
    days_before: int = 5
    days_after: int = 20


# Crash anchors are the onset of the sharp leg (not the local top). The window is
# [anchor - days_before, anchor + days_after].
EVENTS: tuple[StressEvent, ...] = (
    StressEvent(
        "COVID crash",
        "2020-03-12",
        "BTC ~-50% in two days as global markets seized (pre-dates cache)",
    ),
    StressEvent(
        "China mining ban",
        "2021-05-19",
        "BTC ~-50% peak-to-trough over the month on the PRC crackdown",
    ),
    StressEvent(
        "Luna / UST collapse", "2022-05-09", "BTC ~-40% in two weeks as the UST stablecoin depegged"
    ),
    StressEvent(
        "3AC / Celsius liquidation",
        "2022-06-13",
        "broad forced-deleveraging selloff; BTC broke below $20k",
    ),
    StressEvent(
        "FTX collapse", "2022-11-08", "BTC ~-25% in three days on the exchange's insolvency"
    ),
)


# ── pure analytics (unit-tested without real data) ──────────────────────────────


def window_slice(
    series: pd.Series, anchor: pd.Timestamp, days_before: int, days_after: int
) -> pd.Series:
    """The [anchor - days_before, anchor + days_after] slice of a series.

    Signals/returns must be computed on the FULL history *before* slicing so the
    lookback/vol warmup is intact at the window's left edge — this only cuts the
    already-computed series, it never recomputes inside the window."""
    start = anchor - pd.Timedelta(days=days_before)
    end = anchor + pd.Timedelta(days=days_after)
    return series[(series.index >= start) & (series.index <= end)]


def cum_return(returns: pd.Series) -> float:
    """Compounded total return of a per-bar return series."""
    if returns.empty:
        return 0.0
    return float((1.0 + returns).prod() - 1.0)


def max_drawdown(returns: pd.Series) -> float:
    """Worst peak-to-trough drawdown of the equity curve implied by a per-bar
    return series (<= 0; 0.0 if the series never draws down)."""
    if returns.empty:
        return 0.0
    eq = (1.0 + returns).cumprod()
    dd = (eq - eq.cummax()) / eq.cummax()
    return float(dd.min())


def recovery_days(returns: pd.Series) -> float | None:
    """Days from the max-drawdown trough back to the peak that preceded it.

    Returns 0.0 if the series never draws down, and None if it draws down but
    never recovers the prior peak within the series (the caller renders that as
    'not recovered')."""
    if returns.empty:
        return 0.0
    eq = (1.0 + returns).cumprod()
    peak = eq.cummax()
    dd = (eq - peak) / peak
    if dd.min() >= 0.0:
        return 0.0
    trough = dd.idxmin()
    peak_at_trough = peak.loc[trough]
    after = eq[eq.index > trough]
    recovered = after[after >= peak_at_trough]
    if recovered.empty:
        return None
    return (recovered.index[0] - trough).total_seconds() / 86400.0


def short_timing(position: pd.Series, anchor: pd.Timestamp) -> dict:
    """Did the position go short, and when, relative to the crash anchor?

    Returns:
      pos_at_anchor : the held position weight at (or just before) the anchor.
      first_short   : first timestamp in the window where position < 0 (or None).
      days_rel      : (first_short - anchor) in days — negative = flipped short
                      BEFORE the crash (anticipated), positive = flipped short
                      AFTER it (lagging defence). None if it never shorts.
      frac_short    : fraction of window bars spent net short.
      frac_long     : fraction of window bars spent net long (into the crash).
    """
    if position.empty:
        return {
            "pos_at_anchor": float("nan"),
            "first_short": None,
            "days_rel": None,
            "frac_short": 0.0,
            "frac_long": 0.0,
        }
    # asof needs a sorted index; position is bar-indexed so it already is.
    pos_at_anchor = position.asof(anchor)
    neg = position[position < 0]
    first_short = neg.index[0] if len(neg) else None
    days_rel = (first_short - anchor).total_seconds() / 86400.0 if first_short is not None else None
    return {
        "pos_at_anchor": float(pos_at_anchor) if pd.notna(pos_at_anchor) else float("nan"),
        "first_short": first_short,
        "days_rel": days_rel,
        "frac_short": float((position < 0).mean()),
        "frac_long": float((position > 0).mean()),
    }


def to_daily(returns: pd.Series) -> pd.Series:
    """Compound an intraday per-bar return series into calendar-daily returns."""
    if returns.empty:
        return returns
    return (1.0 + returns).resample("1D").prod() - 1.0


def tail_beta(strat_returns: pd.Series, btc_returns: pd.Series, pct: float = 0.05) -> dict:
    """Tail beta of the strategy to BTC on the worst `pct` of BTC days.

    Both series are aligned on their common days; the worst `pct` quantile of BTC
    daily returns selects the tail; on that tail we report Pearson correlation
    (the headline the brief asks for) and the OLS slope (the textbook 'beta').
    A correlation/beta near zero or negative means the book decouples from — or
    inverts — BTC precisely when BTC is in free-fall, which is the whole point of
    a trend-following overlay.
    """
    df = pd.concat([strat_returns.rename("strat"), btc_returns.rename("btc")], axis=1).dropna()
    n_all = len(df)
    if n_all < 20:
        return {
            "n_tail": 0,
            "n_all": n_all,
            "threshold": float("nan"),
            "corr": float("nan"),
            "beta": float("nan"),
            "strat_mean": float("nan"),
            "btc_mean": float("nan"),
        }
    thr = df["btc"].quantile(pct)
    tail = df[df["btc"] <= thr]
    if len(tail) < 3 or tail["btc"].std(ddof=0) == 0.0:
        return {
            "n_tail": len(tail),
            "n_all": n_all,
            "threshold": float(thr),
            "corr": float("nan"),
            "beta": float("nan"),
            "strat_mean": float(tail["strat"].mean()) if len(tail) else float("nan"),
            "btc_mean": float(tail["btc"].mean()) if len(tail) else float("nan"),
        }
    corr = float(tail["strat"].corr(tail["btc"]))
    # OLS slope of strat on btc (beta).
    cov = float(
        ((tail["btc"] - tail["btc"].mean()) * (tail["strat"] - tail["strat"].mean())).mean()
    )
    var = float(((tail["btc"] - tail["btc"].mean()) ** 2).mean())
    beta = cov / var if var > 0 else float("nan")
    return {
        "n_tail": int(len(tail)),
        "n_all": int(n_all),
        "threshold": float(thr),
        "corr": corr,
        "beta": beta,
        "strat_mean": float(tail["strat"].mean()),
        "btc_mean": float(tail["btc"].mean()),
    }


# ── assemble the book from real data ────────────────────────────────────────────


def build_book(
    data: dict,
    params: TsmomParams = DEPLOY,
    fee_bps: float = TAKER_FEE_BPS,
    slippage_bps: float = SLIPPAGE_BPS,
    funding_bps: float = FUNDING_BPS,
) -> dict:
    """Compute, on the FULL history (warmup intact), everything the per-event
    analysis slices into:
        book        : equal-capital 3-major TSMOM net-return series
        bh          : equal-weight buy & hold basket return series (same index)
        net[sym]    : per-asset TSMOM net-return series
        pos[sym]    : per-asset held position-weight series
        btc_ret     : BTC buy & hold daily-able return series (for tail beta)
    """
    net = {
        s: tsmom_net_returns(df, params, fee_bps, slippage_bps, funding_bps)
        for s, df in data.items()
    }
    pos = {s: tsmom_signals(df, params)["position"] for s, df in data.items()}
    frame = pd.DataFrame(net).dropna(how="any")
    book = frame.mean(axis=1)

    closes = pd.DataFrame({s: df["close"].astype(float) for s, df in data.items()})
    closes = closes.reindex(book.index)
    bh = closes.pct_change().mean(axis=1).fillna(0.0)

    btc_key = next((s for s in data if s.startswith("BTC")), None)
    btc_ret = (
        data[btc_key]["close"].astype(float).pct_change() if btc_key else pd.Series(dtype=float)
    )

    return {"book": book, "bh": bh, "net": net, "pos": pos, "btc_ret": btc_ret, "btc_key": btc_key}


def analyse_event(ev: StressEvent, ctx: dict, data: dict) -> dict:
    """Slice the book to the event window and compute the stress metrics. Returns
    a dict with an 'available' flag (False when the window is outside the data)."""
    book, bh, pos = ctx["book"], ctx["bh"], ctx["pos"]
    anchor = pd.Timestamp(ev.anchor, tz="UTC")
    data_start, data_end = book.index[0], book.index[-1]
    win_start = anchor - pd.Timedelta(days=ev.days_before)
    win_end = anchor + pd.Timedelta(days=ev.days_after)

    if win_end < data_start or win_start > data_end:
        return {
            "event": ev,
            "available": False,
            "reason": f"window {win_start.date()}–{win_end.date()} is outside "
            f"the data ({data_start.date()}–{data_end.date()})",
        }

    book_w = window_slice(book, anchor, ev.days_before, ev.days_after)
    bh_w = window_slice(bh, anchor, ev.days_before, ev.days_after)

    # Per-leg short timing (anchor-relative) for each major.
    legs = {
        s: short_timing(window_slice(p, anchor, ev.days_before, ev.days_after), anchor)
        for s, p in pos.items()
    }

    # BTC price drop across the window (peak-to-trough of the close).
    btc_key = ctx["btc_key"]
    btc_close_w = (
        window_slice(data[btc_key]["close"].astype(float), anchor, ev.days_before, ev.days_after)
        if btc_key
        else pd.Series()
    )
    btc_drop = (
        float(btc_close_w.min() / btc_close_w.cummax().max() - 1.0)
        if len(btc_close_w)
        else float("nan")
    )

    return {
        "event": ev,
        "available": True,
        "win_start": book_w.index[0],
        "win_end": book_w.index[-1],
        "n_bars": len(book_w),
        "tsmom_ret": cum_return(book_w),
        "bh_ret": cum_return(bh_w),
        "tsmom_maxdd": max_drawdown(book_w),
        "bh_maxdd": max_drawdown(bh_w),
        "recovery_days": recovery_days(book_w),
        "btc_drop": btc_drop,
        "legs": legs,
        "book_window": book_w,
        "bh_window": bh_w,
    }


# ── reporting ───────────────────────────────────────────────────────────────────


def _fmt_days_rel(d: float | None) -> str:
    if d is None:
        return "never"
    sign = "before" if d < 0 else "after"
    return f"{abs(d):.1f}d {sign}"


def print_report(results: list, tail: dict, fee_bps, slippage_bps, funding_bps):
    p = DEPLOY
    print(
        f"\nSTRESS TEST — deployable TSMOM book (lb={p.lookback}, vol_win="
        f"{p.vol_window}, vol-target {p.target_vol:.0%}, lev cap {p.max_leverage}, "
        f"daily rebal, funding {funding_bps} bp/8h)\n" + "=" * 100
    )
    hdr = (
        f"  {'event':<26} {'window':<24} {'TSMOM':>8} {'B&H':>8} "
        f"{'TSMOM DD':>9} {'B&H DD':>8} {'recover':>9} {'BTC short':>14}"
    )
    print(hdr)
    print("  " + "-" * 96)
    for r in results:
        ev = r["event"]
        if not r["available"]:
            print(f"  {ev.name:<26} {'— ' + r['reason']:<24}")
            continue
        rec = f"{r['recovery_days']:.1f}d" if isinstance(r["recovery_days"], float) else "none"
        btc_leg = next((v for s, v in r["legs"].items() if s.startswith("BTC")), None)
        short_s = _fmt_days_rel(btc_leg["days_rel"]) if btc_leg else "n/a"
        dates = f"{r['win_start'].date()}→{r['win_end'].date()}"
        print(
            f"  {ev.name:<26} {dates:<24} {r['tsmom_ret']*100:>+7.1f}% "
            f"{r['bh_ret']*100:>+7.1f}% {r['tsmom_maxdd']*100:>+8.1f}% "
            f"{r['bh_maxdd']*100:>+7.1f}% {rec:>9} {short_s:>14}"
        )
    print("  " + "-" * 96)
    print(
        f"  TAIL BETA (worst {5}% of BTC days, daily): "
        f"corr={tail['corr']:+.3f}  beta={tail['beta']:+.3f}  "
        f"(n_tail={tail['n_tail']}/{tail['n_all']} days, BTC mean "
        f"{tail['btc_mean']*100:+.2f}% vs strat {tail['strat_mean']*100:+.2f}%)"
    )
    print("=" * 100)
    print(
        "'TSMOM short' = when the BTC leg first turned short relative to the crash\n"
        "anchor. Momentum is a LAGGING defence: it takes the first sharp leg long\n"
        "(trailing return still positive) and shorts the bear that follows — judge\n"
        "it on the +20d window and the tail beta, not the -5/+0d impact day."
    )


# ── HTML report ─────────────────────────────────────────────────────────────────


def _event_figure(r: dict, ctx: dict, data: dict):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    ev = r["event"]
    anchor = pd.Timestamp(ev.anchor, tz="UTC")
    book_w, bh_w = r["book_window"], r["bh_window"]
    tsmom_eq = (1.0 + book_w).cumprod() * 100.0
    bh_eq = (1.0 + bh_w).cumprod() * 100.0
    btc_key = ctx["btc_key"]
    pos_w = window_slice(ctx["pos"][btc_key], anchor, ev.days_before, ev.days_after)

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.66, 0.34],
        vertical_spacing=0.06,
        subplot_titles=[
            f"{ev.name} — strategy vs buy & hold (window = 100)",
            "BTC leg position (signed weight)",
        ],
    )

    fig.add_trace(
        go.Scatter(
            x=tsmom_eq.index,
            y=tsmom_eq.values,
            name="TSMOM book",
            line=dict(color="#4C9BE8", width=2),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=bh_eq.index,
            y=bh_eq.values,
            name="Buy & Hold",
            line=dict(color="#AAAAAA", width=1.5, dash="dot"),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=pos_w.index,
            y=pos_w.values,
            name="BTC position",
            line=dict(color="#F5A623", width=1.5),
            fill="tozeroy",
            fillcolor="rgba(245,166,35,0.15)",
        ),
        row=2,
        col=1,
    )
    fig.add_hline(y=0, line=dict(color="#666", width=1), row=2, col=1)
    # Anchor marker.
    for row in (1, 2):
        fig.add_vline(
            x=anchor.to_pydatetime(),
            line=dict(color="#E84C4C", width=1.5, dash="dash"),
            row=row,
            col=1,
        )
    fig.update_yaxes(title_text="equity", row=1, col=1)
    fig.update_yaxes(title_text="weight", row=2, col=1)
    fig.update_layout(
        template="plotly_dark",
        height=460,
        legend=dict(orientation="h", y=1.04, x=0),
        margin=dict(t=70, b=30),
    )
    return fig


def _tail_figure(tail_df: pd.DataFrame, tail: dict):
    import plotly.graph_objects as go

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=tail_df["btc"] * 100,
            y=tail_df["strat"] * 100,
            mode="markers",
            marker=dict(color="#E84C4C", size=7, opacity=0.7),
            name="worst-5% BTC days",
        )
    )
    if np.isfinite(tail["beta"]):
        xs = np.array([tail_df["btc"].min(), tail_df["btc"].max()]) * 100
        a = tail["strat_mean"] - tail["beta"] * tail["btc_mean"]
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=a * 100 + tail["beta"] * xs,
                mode="lines",
                line=dict(color="#4C9BE8", width=2),
                name=f"beta={tail['beta']:+.2f}, corr={tail['corr']:+.2f}",
            )
        )
    fig.update_layout(
        template="plotly_dark",
        height=420,
        title=f"Tail beta — strategy vs BTC on the worst 5% of BTC days " f"(n={tail['n_tail']})",
        xaxis_title="BTC daily return (%)",
        yaxis_title="strategy daily return (%)",
        legend=dict(orientation="h", y=1.05, x=0),
    )
    return fig


def save_html(
    results: list,
    tail: dict,
    tail_df: pd.DataFrame,
    ctx: dict,
    data: dict,
    funding_bps: float,
    path: str | Path,
) -> Path:
    path = Path(path)
    p = DEPLOY

    # Summary table rows.
    def cell(v, good=None):
        color = "#eee"
        if good is not None:
            color = "#4CB96B" if good else "#E84C4C"
        return f"<td style='color:{color}'>{v}</td>"

    rows = ""
    for r in results:
        ev = r["event"]
        if not r["available"]:
            rows += (
                f"<tr><td>{ev.name}</td>"
                f"<td colspan='7' style='color:#888'>{r['reason']}</td></tr>"
            )
            continue
        btc_leg = next((v for s, v in r["legs"].items() if s.startswith("BTC")), None)
        rec = (
            f"{r['recovery_days']:.1f}d"
            if isinstance(r["recovery_days"], float)
            else "not recovered"
        )
        edge = r["tsmom_ret"] - r["bh_ret"]
        tsmom_ret_s = f"{r['tsmom_ret']*100:+.1f}%"
        bh_ret_s = f"{r['bh_ret']*100:+.1f}%"
        tsmom_dd_s = f"{r['tsmom_maxdd']*100:+.1f}%"
        bh_dd_s = f"{r['bh_maxdd']*100:+.1f}%"
        edge_s = f"{edge*100:+.1f}%"
        short_s = _fmt_days_rel(btc_leg["days_rel"]) if btc_leg else "n/a"
        rows += (
            f"<tr><td>{ev.name}</td>"
            f"<td>{r['win_start'].date()}→{r['win_end'].date()}</td>"
            f"{cell(tsmom_ret_s, r['tsmom_ret'] >= r['bh_ret'])}"
            f"<td>{bh_ret_s}</td>"
            f"{cell(tsmom_dd_s, r['tsmom_maxdd'] >= r['bh_maxdd'])}"
            f"<td>{bh_dd_s}</td>"
            f"<td>{rec}</td>"
            f"<td>{short_s}</td>"
            f"{cell(edge_s, edge >= 0)}</tr>"
        )

    table = f"""
    <table style="border-collapse:collapse;color:#eee;font-family:monospace;font-size:13px;margin:18px auto;min-width:920px">
      <thead><tr style="background:#333">
        <th style="padding:6px 14px;text-align:left">Event</th>
        <th>Window</th><th>TSMOM ret</th><th>B&amp;H ret</th>
        <th>TSMOM maxDD</th><th>B&amp;H maxDD</th><th>Recovery</th>
        <th>BTC short</th><th>Edge</th>
      </tr></thead><tbody>{rows}</tbody>
    </table>"""

    tail_summary = (
        f"<p style='color:#ccc;font-family:monospace;text-align:center'>"
        f"<b>Tail beta</b> (worst 5% of BTC days, daily, full history): "
        f"corr = <b>{tail['corr']:+.3f}</b>, beta = <b>{tail['beta']:+.3f}</b> "
        f"&nbsp;|&nbsp; n_tail = {tail['n_tail']}/{tail['n_all']} days &nbsp;|&nbsp; "
        f"on those days BTC averaged {tail['btc_mean']*100:+.2f}% while the strategy "
        f"averaged {tail['strat_mean']*100:+.2f}%.</p>"
    )

    figs = [_event_figure(r, ctx, data) for r in results if r["available"]]
    if not tail_df.empty and np.isfinite(tail.get("beta", float("nan"))):
        figs.append(_tail_figure(tail_df, tail))

    charts = "\n".join(
        f.to_html(full_html=False, include_plotlyjs="cdn" if i == 0 else False)
        for i, f in enumerate(figs)
    )

    config_line = (
        f"deployable config: lb={p.lookback} ({p.lookback//24}d) momentum, "
        f"vol_window={p.vol_window}, vol-target {p.target_vol:.0%}, "
        f"leverage cap {p.max_leverage}, daily rebalance, funding "
        f"{funding_bps} bp/8h"
    )

    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Stress Test — TSMOM book</title>
<style>
  body {{ background:#1a1a2e; margin:0; padding:24px; }}
  h1 {{ color:#eee; font-family:monospace; text-align:center; }}
  .sub {{ color:#888; font-family:monospace; text-align:center; font-size:12px; margin-top:-6px }}
  td, th {{ padding:5px 14px; border-bottom:1px solid #333; text-align:right; }}
  th:first-child, td:first-child {{ text-align:left; }}
  .note {{ color:#999; font-family:monospace; font-size:12px; max-width:920px; margin:10px auto; line-height:1.5 }}
</style></head><body>
  <h1>Stress Test &amp; Scenario Analysis — TSMOM book</h1>
  <p class="sub">{config_line}</p>
  {table}
  {tail_summary}
  <p class="note">Green TSMOM cells = the strategy beat buy &amp; hold on that metric.
  <b>BTC short</b> = when the BTC leg first turned short relative to the crash anchor
  (red dashed line in each chart). Momentum is a <b>lagging</b> defence: it takes the
  first sharp leg long (the trailing 30d return is still positive going in) and shorts
  the bear that follows — so judge it on the full +20d window and the tail beta, not on
  the impact day. A near-zero / negative tail beta is the goal: it means the book
  decouples from BTC precisely when BTC is in free-fall.</p>
  {charts}
</body></html>"""
    path.write_text(html, encoding="utf-8")
    return path


# ── entrypoint ──────────────────────────────────────────────────────────────────


def run(data: dict, fee_bps: float, slippage_bps: float, funding_bps: float):
    """Build the book, analyse every event, and compute the global tail beta.
    Returns (results, tail, tail_df, ctx)."""
    ctx = build_book(data, DEPLOY, fee_bps, slippage_bps, funding_bps)
    results = [analyse_event(ev, ctx, data) for ev in EVENTS]

    strat_daily = to_daily(ctx["book"])
    btc_daily = to_daily(ctx["btc_ret"])
    tail = tail_beta(strat_daily, btc_daily, pct=0.05)
    tail_df = pd.concat([strat_daily.rename("strat"), btc_daily.rename("btc")], axis=1).dropna()
    if not tail_df.empty:
        tail_df = tail_df[tail_df["btc"] <= tail_df["btc"].quantile(0.05)]
    return results, tail, tail_df, ctx


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", default="data/cache")
    ap.add_argument("--symbols", nargs="+", default=MAJORS)
    ap.add_argument("--timeframe", default=TIMEFRAME)
    ap.add_argument("--fee_bps", type=float, default=float(TAKER_FEE_BPS))
    ap.add_argument("--slippage_bps", type=float, default=float(SLIPPAGE_BPS))
    ap.add_argument("--funding_bps", type=float, default=float(FUNDING_BPS))
    ap.add_argument(
        "--html",
        nargs="?",
        const=str(RESULTS_DIR / "stress_test_report.html"),
        default=None,
        help="write the HTML report (optional path)",
    )
    args = ap.parse_args()

    data = load_multiple_csv(args.dir, args.symbols, args.timeframe)
    if len(data) < 2:
        print("Need at least two majors in data/cache (BTC/ETH/SOL).")
        return 1

    results, tail, tail_df, ctx = run(data, args.fee_bps, args.slippage_bps, args.funding_bps)
    print_report(results, tail, args.fee_bps, args.slippage_bps, args.funding_bps)

    if args.html is not None:
        path = save_html(results, tail, tail_df, ctx, data, args.funding_bps, args.html)
        print(f"\nHTML report → {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
