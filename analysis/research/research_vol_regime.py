"""R1: TSMOM x vol-regime interaction.

Does the validated daily-rebalance TSMOM book earn its Sharpe uniformly, or is
it concentrated in particular volatility regimes? We split each bar's net return
by the realised-vol quartile *known at decision time* (causal), report Sharpe +
HAC t-stat per quartile, then test a tradable overlay: scale the position by
vol-regime and check OOS Sharpe vs the unconditional baseline.

Run: .venv/bin/python3 analysis/research/research_vol_regime.py
"""

from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _harness import load_data, validated_params, ann_sharpe, oos_cutoff, sig
from strategy.tsmom import tsmom_signals, tsmom_net_returns


def expanding_quartile_rank(vol: pd.Series, min_periods: int = 720) -> pd.Series:
    """Causal quartile label (0..3) of each vol obs vs its *trailing* history.

    Uses an expanding window so the threshold at bar t only sees vol[:t]. Avoids
    the look-ahead of full-sample quantiles. Returns NaN before min_periods.
    """
    rank = vol.expanding(min_periods=min_periods).apply(
        lambda w: (w.iloc[-1] > w.iloc[:-1]).mean() if len(w) > 1 else np.nan, raw=False
    )
    # rank in [0,1) -> quartile 0..3
    return (rank * 4).clip(0, 3.999).astype(float)


def main():
    data = load_data()
    p = validated_params()
    print(f"=== R1: TSMOM x vol-regime ===  config lookback={p.lookback} rebal={p.rebalance}\n")

    # Pool the per-asset (return, vol-quartile) pairs. Vol is the SAME annualised
    # realised vol TSMOM uses, lagged to decision time (sig already causal).
    rows = []
    for s, df in data.items():
        sg = tsmom_signals(df, p)
        net = tsmom_net_returns(df, p)
        vol = sg["vol"]  # annualised realised vol at bar t (decision time)
        active = sg["direction"] != 0
        # full-sample quartile (descriptive) AND causal expanding quartile (tradable)
        qf = pd.qcut(vol[active], 4, labels=False, duplicates="drop")
        for ts in net.index[active]:
            rows.append((ts, s, net.loc[ts], vol.loc[ts]))
    R = pd.DataFrame(rows, columns=["ts", "sym", "ret", "vol"]).set_index("ts").sort_index()

    # ---- descriptive: full-sample vol quartile Sharpe ----
    R["q"] = pd.qcut(R["vol"], 4, labels=False)
    print("Full-sample vol-quartile split (descriptive, pooled BTC/ETH/SOL):")
    print(f"{'quartile':<10}{'n':>8}{'mean_ret':>12}{'sharpe':>10}{'HAC_t':>8}{'p':>8}")
    for q in range(4):
        sub = R[R["q"] == q]["ret"]
        sh = ann_sharpe(sub)
        t = sig.mean_tstat(sub)
        pv = sig.normal_two_sided_p(t)
        lo = R[R["q"] == q]["vol"].min()
        hi = R[R["q"] == q]["vol"].max()
        print(
            f"Q{q} ({lo:.2f}-{hi:.2f})".ljust(10)
            + f"{len(sub):>8}{sub.mean()*1e4:>11.2f}b{sh:>10.3f}{t:>8.2f}{pv:>8.3f}"
        )
    print()

    # ---- tradable overlay: scale position by causal vol-regime ----
    # Hypothesis from the split decides the multiplier. We test a monotone
    # de-risk-in-high-vol overlay on the pooled book and compare IS/OOS Sharpe.
    base_rets, ov_rets = {}, {}
    for s, df in data.items():
        sg = tsmom_signals(df, p)
        vol = sg["vol"]
        qr = expanding_quartile_rank(vol)  # 0..3 causal
        # multiplier: full in low/mid vol, de-risk top quartile
        mult = pd.Series(1.0, index=df.index)
        mult[qr >= 3] = 0.5
        close = df["close"].astype(float)
        fwd = close.shift(-1) / close - 1.0
        pos = sg["position"]
        cost = (5.5 + 5.0) / 1e4
        # overlay position
        pos_ov = pos * mult

        def net_of(pp):
            turn = pp.diff().abs().fillna(pp.abs())
            return (pp * fwd - turn * cost).fillna(0.0)

        base_rets[s] = net_of(pos)
        ov_rets[s] = net_of(pos_ov)
    base = pd.DataFrame(base_rets).mean(axis=1)
    ov = pd.DataFrame(ov_rets).mean(axis=1)

    cut = oos_cutoff(base.index)
    for label, mask in [
        ("FULL", base.index == base.index),
        ("IS  ", base.index < cut),
        ("OOS ", base.index >= cut),
    ]:
        b = base[mask]
        o = ov[mask]
        b = b[b != 0]
        o = o[o != 0]
        print(
            f"{label}  baseline Sharpe {ann_sharpe(b):>6.3f}   "
            f"vol-derisk overlay Sharpe {ann_sharpe(o):>6.3f}   "
            f"delta {ann_sharpe(o)-ann_sharpe(b):>+6.3f}"
        )

    # bootstrap CI on the OOS delta
    oosb = base[base.index >= cut]
    ooso = ov[ov.index >= cut]
    diff = ooso - oosb
    diff = diff[base[base.index >= cut] != 0]
    t = sig.mean_tstat(diff)
    pv = sig.normal_two_sided_p(t)
    print(
        f"\nOOS overlay-minus-baseline per-bar return: HAC t={t:.2f} p={pv:.3f} "
        f"(mean {diff.mean()*1e4:+.3f}bp/bar)"
    )


if __name__ == "__main__":
    main()
