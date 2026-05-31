"""
Performance analysis and visualisation for BacktestResult objects.

Generates a self-contained HTML report with:
  - Equity curve vs buy-and-hold
  - Drawdown chart
  - Trade PnL distribution (histogram)
  - Monthly returns heatmap
  - Summary stats table

Usage:
    from analysis.report import save_report
    save_report(result, symbol, path="results/report.html")
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

if TYPE_CHECKING:
    from backtest.engine import BacktestResult

from config.settings import RESULTS_DIR

# ── Helpers ───────────────────────────────────────────────────────────────────


def _drawdown_series(equity: pd.Series) -> pd.Series:
    peak = equity.cummax()
    return (equity - peak) / peak


def _buy_and_hold(
    df_ohlcv: pd.DataFrame, equity_index: pd.DatetimeIndex, initial_equity: float
) -> pd.Series:
    """Compute buy-and-hold equity curve aligned to the backtest equity index."""
    start_price = df_ohlcv["close"].asof(equity_index[0])
    end_prices = df_ohlcv["close"].reindex(equity_index, method="ffill")
    return initial_equity * end_prices / start_price


def _monthly_returns(trades: list) -> pd.DataFrame:
    """Pivot table: rows = year, cols = month, values = sum of pnl_pct."""
    if not trades:
        return pd.DataFrame()
    df = pd.DataFrame([{"date": t.exit_time, "pnl_pct": t.pnl_pct} for t in trades])
    df["date"] = pd.to_datetime(df["date"])
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    pivot = df.groupby(["year", "month"])["pnl_pct"].sum().unstack(fill_value=0)
    return pivot


# ── Charts ────────────────────────────────────────────────────────────────────


def _fig_equity_drawdown(
    result: "BacktestResult", df_ohlcv: pd.DataFrame | None = None
) -> go.Figure:
    eq = result.equity_curve
    dd = _drawdown_series(eq)
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.65, 0.35],
        vertical_spacing=0.04,
        subplot_titles=["Equity Curve", "Drawdown"],
    )

    # Equity
    fig.add_trace(
        go.Scatter(
            x=eq.index,
            y=eq.values,
            mode="lines",
            name="Strategy",
            line=dict(color="#4C9BE8", width=2),
        ),
        row=1,
        col=1,
    )

    # Buy-and-hold overlay
    if df_ohlcv is not None and not df_ohlcv.empty:
        try:
            bh = _buy_and_hold(df_ohlcv, eq.index, eq.iloc[0])
            fig.add_trace(
                go.Scatter(
                    x=bh.index,
                    y=bh.values,
                    mode="lines",
                    name="Buy & Hold",
                    line=dict(color="#AAAAAA", width=1.5, dash="dot"),
                ),
                row=1,
                col=1,
            )
        except Exception:
            pass

    # Drawdown fill
    fig.add_trace(
        go.Scatter(
            x=dd.index,
            y=dd.values * 100,
            mode="lines",
            name="Drawdown %",
            fill="tozeroy",
            line=dict(color="#E84C4C", width=1),
            fillcolor="rgba(232,76,76,0.25)",
        ),
        row=2,
        col=1,
    )

    fig.update_yaxes(title_text="USDT", row=1, col=1)
    fig.update_yaxes(title_text="%", row=2, col=1)
    fig.update_layout(
        title=f"Equity & Drawdown — {result.symbol}",
        template="plotly_dark",
        legend=dict(orientation="h", y=1.02, x=0),
        height=600,
        margin=dict(t=80, b=40),
    )
    return fig


def _fig_pnl_distribution(result: "BacktestResult") -> go.Figure:
    pnls = [t.pnl_pct * 100 for t in result.trades]
    if not pnls:
        return go.Figure()

    winners = [p for p in pnls if p > 0]
    losers = [p for p in pnls if p <= 0]

    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=losers,
            name="Losses",
            marker_color="rgba(232,76,76,0.75)",
            xbins=dict(size=0.2),
        )
    )
    fig.add_trace(
        go.Histogram(
            x=winners,
            name="Wins",
            marker_color="rgba(76,155,232,0.75)",
            xbins=dict(size=0.2),
        )
    )
    fig.update_layout(
        barmode="overlay",
        title=f"Trade PnL Distribution — {result.symbol}",
        xaxis_title="Return per Trade (%)",
        yaxis_title="Count",
        template="plotly_dark",
        height=380,
    )
    return fig


def _fig_monthly_heatmap(result: "BacktestResult") -> go.Figure | None:
    pivot = _monthly_returns(result.trades)
    if pivot.empty or len(pivot) < 2:
        return None

    month_names = [
        "Jan",
        "Feb",
        "Mar",
        "Apr",
        "May",
        "Jun",
        "Jul",
        "Aug",
        "Sep",
        "Oct",
        "Nov",
        "Dec",
    ]
    z_data = []
    y_labels = []
    for year, row in pivot.iterrows():
        row_vals = [row.get(m, 0) * 100 for m in range(1, 13)]
        z_data.append(row_vals)
        y_labels.append(str(year))

    z_arr = np.array(z_data, dtype=float)
    max_abs = max(np.abs(z_arr).max(), 0.01)

    fig = go.Figure(
        go.Heatmap(
            z=z_arr,
            x=month_names,
            y=y_labels,
            colorscale=[
                [0, "rgb(200,50,50)"],
                [0.5, "rgb(30,30,30)"],
                [1, "rgb(50,180,100)"],
            ],
            zmin=-max_abs,
            zmax=max_abs,
            colorbar=dict(title="%"),
            text=[[f"{v:.1f}%" for v in row] for row in z_arr],
            texttemplate="%{text}",
            hovertemplate="Year=%{y} Month=%{x}<br>Return=%{z:.2f}%<extra></extra>",
        )
    )
    fig.update_layout(
        title=f"Monthly Returns — {result.symbol}",
        template="plotly_dark",
        height=max(250, 60 * len(y_labels) + 100),
    )
    return fig


def _fig_exit_breakdown(result: "BacktestResult") -> go.Figure:
    from collections import Counter

    reasons = Counter(t.exit_reason for t in result.trades)
    labels = list(reasons.keys())
    values = list(reasons.values())
    colors = {"tp": "#4CB96B", "sl": "#E84C4C", "signal_exit": "#F5A623", "eod": "#AAAAAA"}
    marker_colors = [colors.get(l, "#888888") for l in labels]

    fig = go.Figure(
        go.Pie(
            labels=labels,
            values=values,
            marker=dict(colors=marker_colors),
            hole=0.4,
            textinfo="label+percent",
        )
    )
    fig.update_layout(
        title=f"Exit Breakdown — {result.symbol}",
        template="plotly_dark",
        height=350,
        showlegend=False,
    )
    return fig


# ── Monte-Carlo bootstrap ───────────────────────────────────────────────────


def _fig_montecarlo(mc: dict, symbol: str) -> go.Figure | None:
    """Histograms of the bootstrapped total-return, max-drawdown and Sharpe
    distributions, with P5/median/P95 markers. Requires bootstrap(...,
    return_samples=True)."""
    samples = mc.get("samples")
    if not samples:
        return None
    fig = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=["Total Return", "Max Drawdown", "Sharpe"],
        horizontal_spacing=0.07,
    )
    panels = [
        (
            np.asarray(samples["returns"]) * 100,
            "#4C9BE8",
            1,
            (mc["return_p5"] * 100, mc["return_median"] * 100, mc["return_p95"] * 100),
        ),
        (
            np.asarray(samples["max_dds"]) * 100,
            "#E84C4C",
            2,
            (mc["maxdd_p95"] * 100, mc["maxdd_median"] * 100, 0.0),
        ),
        (
            np.asarray(samples["sharpes"]),
            "#4CB96B",
            3,
            (mc["sharpe_p5"], mc["sharpe_median"], mc["sharpe_p95"]),
        ),
    ]
    for data, color, col, (p5, med, p95) in panels:
        fig.add_trace(
            go.Histogram(
                x=data,
                marker_color=color,
                opacity=0.8,
                nbinsx=50,
                showlegend=False,
            ),
            row=1,
            col=col,
        )
        for x, dash in ((p5, "dot"), (med, "solid"), (p95, "dot")):
            fig.add_vline(x=x, line=dict(color="#EEE", width=1, dash=dash), row=1, col=col)
    fig.update_layout(
        title=f"Monte-Carlo Bootstrap ({mc['n_sims']:,} resamples of {mc['n_trades']} trades) — {symbol}",
        template="plotly_dark",
        height=340,
        margin=dict(t=80, b=40),
        bargap=0.02,
    )
    fig.update_xaxes(title_text="%", row=1, col=1)
    fig.update_xaxes(title_text="%", row=1, col=2)
    fig.update_xaxes(title_text="ratio", row=1, col=3)
    return fig


def _montecarlo_table(mc: dict) -> str:
    """A compact confidence-interval table for the bootstrap distribution."""

    def row(label, p5, med, p95, fmt):
        return (
            f"<tr><td>{label}</td><td>{fmt(p5)}</td>" f"<td>{fmt(med)}</td><td>{fmt(p95)}</td></tr>"
        )

    def pc(v):
        return f"{v:+.1%}"

    def rt(v):
        return f"{v:.2f}"

    dd_extra = "".join(
        f"<tr><td>P(maxDD &gt; {k.replace('prob_dd_gt_','').replace('pct','')}%)</td>"
        f"<td colspan='3' style='text-align:center'>{v:.1%}</td></tr>"
        for k, v in mc.items()
        if k.startswith("prob_dd_gt_")
    )
    return f"""
    <h3 style="color:#aaa;font-family:monospace;text-align:center">
      Monte-Carlo Confidence Intervals
    </h3>
    <table style="border-collapse:collapse;color:#eee;font-family:monospace;font-size:13px;margin:10px auto">
      <thead><tr style="background:#333">
        <th style="padding:6px 16px;text-align:left">Metric</th>
        <th style="padding:6px 16px">P5</th>
        <th style="padding:6px 16px">Median</th>
        <th style="padding:6px 16px">P95</th>
      </tr></thead>
      <tbody>
        {row("Total return", mc["return_p5"], mc["return_median"], mc["return_p95"], pc)}
        {row("Max drawdown", mc["maxdd_p95"], mc["maxdd_median"], 0.0, pc)}
        {row("Sharpe", mc["sharpe_p5"], mc["sharpe_median"], mc["sharpe_p95"], rt)}
        <tr><td>P(loss)</td><td colspan='3' style='text-align:center'>{mc["prob_loss"]:.1%}</td></tr>
        {dd_extra}
      </tbody>
    </table>
    """


# ── Public API ────────────────────────────────────────────────────────────────


def save_report(
    result: "BacktestResult",
    df_ohlcv: pd.DataFrame | None = None,
    path: str | Path | None = None,
    mc_stats: dict | None = None,
) -> Path:
    """
    Build a self-contained HTML report and write it to *path*.
    Returns the path written.

    If *mc_stats* (the output of analysis.montecarlo.bootstrap, ideally with
    ``return_samples=True``) is supplied, a Monte-Carlo section with bootstrap
    confidence intervals on return / max-drawdown / Sharpe is appended.
    """
    if path is None:
        safe_sym = result.symbol.replace("/", "_").replace(":", "_")
        path = RESULTS_DIR / f"{safe_sym}_report.html"
    path = Path(path)

    figs: list[go.Figure] = []
    figs.append(_fig_equity_drawdown(result, df_ohlcv))
    figs.append(_fig_pnl_distribution(result))

    heatmap = _fig_monthly_heatmap(result)
    if heatmap is not None:
        figs.append(heatmap)

    figs.append(_fig_exit_breakdown(result))

    # Monte-Carlo bootstrap section (optional)
    mc_table_html = ""
    if mc_stats and "error" not in mc_stats:
        mc_fig = _fig_montecarlo(mc_stats, result.symbol)
        if mc_fig is not None:
            figs.append(mc_fig)
        mc_table_html = _montecarlo_table(mc_stats)

    # Stats table
    m = result.metrics()
    stats_rows = "".join(
        f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in m.items() if k != "symbol"
    )
    stats_html = f"""
    <table style="border-collapse:collapse;color:#eee;font-family:monospace;font-size:13px;margin:20px auto">
      <thead><tr style="background:#333">
        <th style="padding:6px 16px;text-align:left">Metric</th>
        <th style="padding:6px 16px;text-align:right">Value</th>
      </tr></thead>
      <tbody>{stats_rows}</tbody>
    </table>
    """

    # Combine into single HTML
    charts_html = "\n".join(
        fig.to_html(full_html=False, include_plotlyjs="cdn" if i == 0 else False)
        for i, fig in enumerate(figs)
    )

    trade_rows = ""
    for t in result.trades[-50:]:  # last 50 trades
        pnl_color = "#4CB96B" if t.net_pnl > 0 else "#E84C4C"
        cost = t.fee + t.funding
        trade_rows += (
            f"<tr>"
            f"<td>{t.entry_time}</td>"
            f"<td>{t.side}</td>"
            f"<td>{t.entry_price:.2f}</td>"
            f"<td>{t.exit_price:.2f}</td>"
            f"<td>{t.exit_reason}</td>"
            f"<td style='color:{pnl_color}'>{t.net_pnl:+.2f}</td>"
            f"<td style='color:#999'>{cost:.2f}</td>"
            f"</tr>"
        )
    trades_html = (
        f"""
    <h3 style="color:#aaa;font-family:monospace;text-align:center">Last 50 Trades</h3>
    <table style="border-collapse:collapse;color:#eee;font-family:monospace;font-size:12px;margin:10px auto">
      <thead><tr style="background:#333">
        <th style="padding:4px 12px">Entry Time</th>
        <th>Side</th><th>Entry</th><th>Exit</th><th>Reason</th><th>Net PnL $</th><th>Cost $</th>
      </tr></thead>
      <tbody>{trade_rows}</tbody>
    </table>
    """
        if result.trades
        else ""
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Backtest Report — {result.symbol}</title>
  <style>
    body {{ background:#1a1a2e; margin:0; padding:20px; }}
    h1   {{ color:#eee; font-family:monospace; text-align:center; }}
    td   {{ padding:4px 16px; border-bottom:1px solid #333; }}
  </style>
</head>
<body>
  <h1>Backtest Report — {result.symbol}</h1>
  {stats_html}
  {charts_html}
  {mc_table_html}
  {trades_html}
</body>
</html>"""

    path.write_text(html, encoding="utf-8")
    return path


def print_summary(result: "BacktestResult") -> None:
    """Pretty-print metrics and per-exit-reason breakdown to stdout."""
    m = result.metrics()
    width = 50
    print(f"\n{'═' * width}")
    print(f"  {result.symbol}")
    print(f"{'═' * width}")
    for k, v in m.items():
        print(f"  {k:<20}: {v}")

    if result.trades:
        from collections import Counter

        reasons = Counter(t.exit_reason for t in result.trades)
        print("\n  Exit breakdown:")
        for r, n in sorted(reasons.items(), key=lambda x: -x[1]):
            pct = n / len(result.trades)
            avg_pnl = np.mean([t.pnl_pct for t in result.trades if t.exit_reason == r]) * 100
            print(f"    {r:<14}: {n:3d} trades  ({pct:.0%})  avg {avg_pnl:+.2f}%")
    print(f"{'═' * width}\n")
