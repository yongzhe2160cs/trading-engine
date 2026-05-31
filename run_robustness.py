#!/usr/bin/env python3
"""
Parameter robustness / sensitivity analysis.

For each core parameter, sweeps through a range of values while holding
all others at defaults. Measures Sharpe, return, max-DD, win-rate across
5 synthetic seeds to get stable averages.

Outputs:
  results/sensitivity_<param>.csv  — per-parameter sweep tables
  results/robustness_summary.csv   — ranked sensitivity summary
  results/robustness_report.html   — interactive plotly report

Usage:
    python run_robustness.py [--days 365] [--seeds 42 7 13 99 55]
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from run_dryrun import make_price_series
from analysis.sensitivity import run_sensitivity, build_sensitivity_report, SENSITIVITY_GRID
from config.settings import StrategyParams, RESULTS_DIR
from utils.logger import get_logger

log = get_logger("robustness")


def plot_sensitivity_html(
    dfs: list[pd.DataFrame],
    output_path: Path,
) -> None:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    params_to_plot = list(SENSITIVITY_GRID.keys())
    n = len(params_to_plot)
    cols = 3
    rows = (n + cols - 1) // cols

    fig = make_subplots(
        rows=rows,
        cols=cols,
        subplot_titles=params_to_plot,
        vertical_spacing=0.12,
    )

    for idx, param_name in enumerate(params_to_plot):
        r = idx // cols + 1
        c = idx % cols + 1
        values = SENSITIVITY_GRID[param_name]
        sweep = run_sensitivity(dfs, param_name, values)
        if sweep.empty:
            continue

        # Sharpe line
        fig.add_trace(
            go.Scatter(
                x=sweep.index.tolist(),
                y=sweep["sharpe"].tolist(),
                mode="lines+markers",
                name=param_name,
                line=dict(width=2),
                marker=dict(size=7),
                showlegend=False,
            ),
            row=r,
            col=c,
        )

        # Mark default value
        default_val = getattr(StrategyParams(), param_name, None)
        if default_val is not None and default_val in sweep.index:
            default_sharpe = sweep.loc[default_val, "sharpe"]
            fig.add_trace(
                go.Scatter(
                    x=[default_val],
                    y=[default_sharpe],
                    mode="markers",
                    marker=dict(size=12, color="gold", symbol="star"),
                    name="default",
                    showlegend=(idx == 0),
                ),
                row=r,
                col=c,
            )

        fig.update_xaxes(title_text=param_name, row=r, col=c)
        fig.update_yaxes(title_text="Sharpe" if c == 1 else "", row=r, col=c)

    fig.update_layout(
        title="Parameter Sensitivity — Sharpe vs Each Parameter<br>"
        "<sup>Gold star = default value | Averaged over 5 synthetic seeds</sup>",
        template="plotly_dark",
        height=300 * rows,
        margin=dict(t=100),
    )
    output_path.write_text(
        fig.to_html(full_html=True, include_plotlyjs="cdn"),
        encoding="utf-8",
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=365)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 13, 99, 55])
    args = ap.parse_args()

    log.info(f"Generating {len(args.seeds)} synthetic datasets ({args.days} days each)…")
    dfs = [make_price_series(days=args.days, seed=s) for s in args.seeds]

    log.info("Running sensitivity sweeps…")
    summary = build_sensitivity_report(dfs, save_csv=True)

    print("\n" + "=" * 75)
    print("  PARAMETER SENSITIVITY SUMMARY  (avg across synthetic seeds)")
    print("=" * 75)

    # Show Sharpe sensitivity table
    sharpe_tbl = summary[summary["metric"] == "sharpe"].sort_values("range", ascending=False)[
        ["param", "min", "mean", "max", "std", "range"]
    ]
    print("\n  Sharpe sensitivity (sorted by range — larger = more sensitive):")
    print(sharpe_tbl.to_string(index=False, float_format="{:.2f}".format))

    # Show return sensitivity
    ret_tbl = summary[summary["metric"] == "total_return"].sort_values("range", ascending=False)[
        ["param", "min", "mean", "max", "std"]
    ]
    print("\n  Return % sensitivity:")
    print(ret_tbl.to_string(index=False, float_format="{:.2f}".format))

    # Robustness score: lower range + lower std = more robust
    sharpe_summary = summary[summary["metric"] == "sharpe"].copy()
    sharpe_summary["robust_score"] = 1 / (sharpe_summary["std"].abs() + 0.01)
    sharpe_summary = sharpe_summary.sort_values("robust_score", ascending=False)
    print("\n  Most stable params (by Sharpe std across sweep range):")
    for _, row in sharpe_summary.head(5).iterrows():
        print(
            f"    {row['param']:<18}  Sharpe std={row['std']:.3f}  "
            f"range=[{row['min']:.2f}, {row['max']:.2f}]"
        )

    print("\n  Least stable params:")
    for _, row in sharpe_summary.tail(3).iterrows():
        print(
            f"    {row['param']:<18}  Sharpe std={row['std']:.3f}  "
            f"range=[{row['min']:.2f}, {row['max']:.2f}]"
        )

    # Save summary
    summary.to_csv(RESULTS_DIR / "robustness_summary.csv", index=False)
    log.info("Saved robustness_summary.csv")

    # HTML report
    log.info("Generating HTML sensitivity charts…")
    html_path = RESULTS_DIR / "robustness_report.html"
    try:
        plot_sensitivity_html(dfs, html_path)
        log.info(f"HTML report saved → {html_path} ({html_path.stat().st_size // 1024} KB)")
    except Exception as e:
        log.warning(f"HTML report failed: {e}")

    print("=" * 75)


if __name__ == "__main__":
    main()
