#!/usr/bin/env python3
"""
Multiple-testing / overfitting audit for the TSMOM parameter search.

Everything in ``run_tsmom_significance.py`` controls for *serial dependence* in a
single return series. None of it corrects for the elephant in the room: this
project's headline Sharpe was selected as the **best of dozens of tried
configurations** (universe widening, signal enhancements, ML, three alt
strategies, five-plus crypto-alpha hypotheses). A Sharpe chosen as the maximum
over many trials is biased upward even when the true edge is zero — the classic
backtest-overfitting trap.

This runner scores the TSMOM parameter grid through the two model-free
corrections added to ``analysis.significance``:

  * **Combinatorially Symmetric Cross-Validation (CSCV)** → the Probability of
    Backtest Overfitting (PBO): how often the in-sample-best config underperforms
    the out-of-sample median across every IS/OOS block split.
  * **Deflated Sharpe Ratio (DSR)** → P(true SR > 0) for the config we would
    actually ship, after deflating its Sharpe by the Sharpe expected as the max
    of N noise trials (skew/kurtosis-adjusted).

López de Prado's informal "deploy" bar is **DSR > 0.95 and PBO < 0.20**. The
verdict is written to ``results/OVERFITTING_FINDINGS.md`` and printed.

Run: python3 run_overfitting_audit.py --dir data/cache --n-splits 16

NOTE for tests (Session 3): invariants live on the library functions, not here —
  * cscv_pbo on N identical columns -> PBO == 0.5 (no preference; tie convention).
  * cscv_pbo where one column dominates IS and OOS in every split -> PBO == 0.0.
  * deflated_sharpe_ratio(x, n_trials=1, var_trial_sharpe=0) applies no deflation
    (sr_expected_max_ann == 0) -> DSR is the plain skew/kurt-adjusted P(SR>0).
  * expected_max_sharpe is monotonically increasing in n_trials.
This driver's own invariant: the shipped/best column index is chosen by the
full-sample Sharpe and is the column passed to deflated_sharpe_ratio.
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import pandas as pd

from config.settings import TIMEFRAME, TAKER_FEE_BPS, SLIPPAGE_BPS, FUNDING_BPS
from data.csv_loader import load_multiple_csv
from strategy.tsmom import TsmomParams, tsmom_net_returns
from analysis.significance import (
    cscv_pbo,
    deflated_sharpe_ratio,
    format_overfitting_report,
    var_of_per_period_sharpes,
    annualised_sharpe,
)

MAJORS = ["BTC_USDT_USDT", "ETH_USDT_USDT", "SOL_USDT_USDT"]
BARS_PER_YEAR = 24 * 365

# The grid actually searched across the project's TSMOM validation history.
GRID = {
    "lookback": [336, 504, 720, 1008],
    "vol_window": [168, 336, 504],
    "target_vol": [0.15, 0.20, 0.30],
}


def grid_configs(rebalance: int) -> list[tuple[str, TsmomParams]]:
    """The full Cartesian product of the searched grid as (label, params)."""
    out = []
    for lb, vw, tv in itertools.product(GRID["lookback"], GRID["vol_window"], GRID["target_vol"]):
        label = f"lb={lb} vw={vw} tv={tv:.2f}"
        out.append(
            (
                label,
                TsmomParams(
                    lookback=lb,
                    vol_window=vw,
                    target_vol=tv,
                    max_leverage=1.0,
                    rebalance=rebalance,
                    bars_per_year=BARS_PER_YEAR,
                ),
            )
        )
    return out


def build_returns_matrix(
    data: dict,
    configs: list[tuple[str, TsmomParams]],
    fee_bps: float,
    slippage_bps: float,
    funding_bps: float,
    book: str,
) -> tuple[np.ndarray, list[str], pd.DatetimeIndex]:
    """Per-bar net-return matrix (T, N_configs) on the common index.

    ``book`` is either a single symbol key or ``"BOOK"`` (equal-weight mean of
    the three majors). Each column is one grid config's net return series; all
    columns are aligned on the intersection index so the rows are comparable.
    """
    cols: dict[str, pd.Series] = {}
    for label, p in configs:
        if book == "BOOK":
            per_asset = {
                sym: tsmom_net_returns(df, p, fee_bps, slippage_bps, funding_bps)
                for sym, df in data.items()
            }
            series = pd.DataFrame(per_asset).dropna(how="any").mean(axis=1)
        else:
            series = tsmom_net_returns(data[book], p, fee_bps, slippage_bps, funding_bps)
        cols[label] = series
    frame = pd.DataFrame(cols).dropna(how="any")
    return frame.to_numpy(), list(frame.columns), frame.index


def audit_one(
    name: str,
    matrix: np.ndarray,
    labels: list[str],
    n_splits: int,
) -> dict:
    """Run CSCV PBO + DSR on one return matrix and return a structured result."""
    # Config we would actually ship = the full-sample Sharpe maximiser.
    full_sr = np.array(
        [annualised_sharpe(matrix[:, j], BARS_PER_YEAR) for j in range(matrix.shape[1])]
    )
    best = int(np.argmax(full_sr))
    pbo = cscv_pbo(matrix, n_splits=n_splits, metric="sharpe", seed=0)
    dsr = deflated_sharpe_ratio(
        matrix[:, best],
        n_trials=matrix.shape[1],
        var_trial_sharpe=var_of_per_period_sharpes(matrix),
        periods_per_year=BARS_PER_YEAR,
    )
    return {
        "name": name,
        "best_label": labels[best],
        "best_sharpe_ann": float(full_sr[best]),
        "pbo": pbo,
        "dsr": dsr,
    }


def write_findings(path: Path, results: list[dict], meta: dict) -> None:
    lines = [
        "# Overfitting Audit — Deflated Sharpe Ratio + PBO (CSCV)",
        "",
        "> Generated by `run_overfitting_audit.py`. Model-free corrections for the",
        "> fact that the shipped TSMOM Sharpe was selected as the best of a large",
        "> parameter/strategy search. Deploy bar (López de Prado): **DSR > 0.95**",
        "> and **PBO < 0.20**.",
        "",
        f"- Grid: {meta['n_configs']} configs "
        f"(lookback×vol_window×target_vol = "
        f"{len(GRID['lookback'])}×{len(GRID['vol_window'])}×{len(GRID['target_vol'])})",
        f"- Costs: {meta['fee_bps']}+{meta['slippage_bps']} bps/turnover, "
        f"funding {meta['funding_bps']} bps/8h, rebalance every {meta['rebalance']} bars",
        f"- CSCV splits (S): {meta['n_splits']}  →  " f"C(S,S/2) combinations evaluated per book",
        f"- Bars per book: {meta['n_bars']} (common index)",
        "",
        "| Book | Best config (full-sample) | Sharpe (ann) | SR exp-max | "
        "DSR=P(SR>0) | PBO | Verdict |",
        "|------|---------------------------|-------------:|-----------:|"
        "------------:|----:|---------|",
    ]
    for r in results:
        d, p = r["dsr"], r["pbo"]
        verdict = "✅ deploy bar" if (d["significant_5pct"] and p["pbo"] < 0.20) else "⚠️ below bar"
        lines.append(
            f"| {r['name']} | `{r['best_label']}` | "
            f"{d['sr_observed_ann']:+.2f} | {d['sr_expected_max_ann']:+.2f} | "
            f"{d['dsr']:.3f} | {p['pbo']:.3f} | {verdict} |"
        )
    lines += ["", "## Detail", ""]
    for r in results:
        lines.append("```")
        lines.append(format_overfitting_report(r["dsr"], r["pbo"], label=r["name"]))
        lines.append("```")
        lines.append("")
    lines += [
        "## How to read this",
        "",
        "- **DSR** deflates the observed Sharpe by the Sharpe you would expect as",
        "  the *maximum* of N noise trials (here N = grid size), adjusted for the",
        "  return series' skew and kurtosis. DSR is the probability the true Sharpe",
        "  is positive *after* that haircut. A high raw Sharpe with a low DSR means",
        "  the headline number is mostly selection bias.",
        "- **PBO** is the fraction of in-sample/out-of-sample block splits where the",
        "  IS-best config lands at or below the OOS median — a direct, model-free",
        "  overfitting frequency. PBO near 0.5 means the IS ranking carries no OOS",
        "  information (pure overfit); PBO near 0 means the winner generalises.",
        "- If the shipped config fails the bar, the right response is to **reduce",
        "  live size or widen the deployable band**, not to add another feature to",
        "  the search (which only inflates N and lowers the next DSR).",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", default="data/cache")
    ap.add_argument("--symbols", nargs="+", default=MAJORS)
    ap.add_argument("--timeframe", default=TIMEFRAME)
    ap.add_argument("--fee_bps", type=float, default=TAKER_FEE_BPS)
    ap.add_argument("--slippage_bps", type=float, default=float(SLIPPAGE_BPS))
    ap.add_argument("--funding_bps", type=float, default=float(FUNDING_BPS))
    ap.add_argument("--rebalance", type=int, default=24)
    ap.add_argument(
        "--n-splits",
        type=int,
        default=16,
        help="CSCV blocks S (even, 4..16). C(S,S/2) combinations are evaluated.",
    )
    ap.add_argument("--out", default="results/OVERFITTING_FINDINGS.md")
    args = ap.parse_args()

    data = load_multiple_csv(args.dir, args.symbols, args.timeframe)
    if not data:
        print("No data loaded.")
        return 1

    configs = grid_configs(args.rebalance)
    print(f"\nOVERFITTING AUDIT — DSR + PBO (CSCV, S={args.n_splits})\n" + "=" * 78)
    print(
        f"grid: {len(configs)} configs  |  costs {args.fee_bps}+{args.slippage_bps} "
        f"bps/turnover, funding {args.funding_bps} bps/8h, rebalance {args.rebalance}"
    )
    print("deploy bar: DSR > 0.95 AND PBO < 0.20\n")

    # Audit the diversified book (the deployed object) and SOL alone (the
    # single-name edge the project converged on).
    books = [("BOOK (BTC/ETH/SOL equal-wt)", "BOOK")]
    for sym in args.symbols:
        books.append((sym, sym))

    results = []
    n_bars = 0
    for name, key in books:
        matrix, labels, index = build_returns_matrix(
            data, configs, args.fee_bps, args.slippage_bps, args.funding_bps, key
        )
        if matrix.shape[0] < args.n_splits * 2 or matrix.shape[1] < 2:
            print(f"skip {name}: insufficient data ({matrix.shape})")
            continue
        n_bars = matrix.shape[0]
        res = audit_one(name, matrix, labels, args.n_splits)
        results.append(res)
        print(format_overfitting_report(res["dsr"], res["pbo"], label=name))
        print()

    if not results:
        print("No book had enough data to audit.")
        return 1

    meta = {
        "n_configs": len(configs),
        "fee_bps": args.fee_bps,
        "slippage_bps": args.slippage_bps,
        "funding_bps": args.funding_bps,
        "rebalance": args.rebalance,
        "n_splits": args.n_splits,
        "n_bars": n_bars,
    }
    out = Path(args.out)
    write_findings(out, results, meta)
    print("=" * 78)
    print(f"findings written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
