"""R8: Correlation-regime gross scaling.

The equal-weight BTC/ETH/SOL book relies on cross-asset diversification. When
the three become highly correlated (effective N -> 1), the book's gross risk
concentrates and drawdowns deepen. Hypothesis: scale gross exposure down when
trailing pairwise correlation is high (causal), improving risk-adjusted return.

Tests: per-bar net-return Sharpe split by trailing-correlation quartile, and a
de-gross overlay (0.5x gross in the top causal correlation quartile), IS/OOS.

Run: .venv/bin/python3 analysis/research/research_corr_regime.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _harness import load_data, validated_params, ann_sharpe, oos_cutoff, sig, SYMBOLS
from strategy.tsmom import tsmom_signals


def avg_pairwise_corr(rets: pd.DataFrame, window: int) -> pd.Series:
    """Causal mean pairwise correlation of the 3 assets over a trailing window."""
    pairs = [("BTC/USDT:USDT", "ETH/USDT:USDT"),
             ("BTC/USDT:USDT", "SOL/USDT:USDT"),
             ("ETH/USDT:USDT", "SOL/USDT:USDT")]
    cs = [rets[a].rolling(window).corr(rets[b]) for a, b in pairs]
    return sum(cs) / len(cs)


def expanding_quartile_rank(x: pd.Series, min_periods: int = 720) -> pd.Series:
    r = x.expanding(min_periods=min_periods).apply(
        lambda w: (w.iloc[-1] > w.iloc[:-1]).mean() if len(w) > 1 else np.nan, raw=False)
    return (r * 4).clip(0, 3.999)


def main():
    data = load_data()
    p = validated_params()
    cost = (5.5 + 5.0) / 1e4
    CORR_WIN = 168
    print(f"=== R8: Correlation-regime gross scaling (corr window={CORR_WIN}h) ===\n")

    closes = pd.DataFrame({s: df["close"].astype(float) for s, df in data.items()})
    rets = closes.pct_change()
    corr = avg_pairwise_corr(rets, CORR_WIN)

    # per-asset positions & net
    pos_all, net_all, fwd_all = {}, {}, {}
    for s, df in data.items():
        sg = tsmom_signals(df, p)
        close = df["close"].astype(float)
        fwd = close.shift(-1) / close - 1.0
        pos = sg["position"]
        turn = pos.diff().abs().fillna(pos.abs())
        pos_all[s] = pos; fwd_all[s] = fwd
        net_all[s] = (pos * fwd - turn * cost).fillna(0.0)
    pooled = pd.DataFrame(net_all).mean(axis=1)

    # split pooled net by corr quartile (corr aligned to decision bar)
    df2 = pd.DataFrame({"ret": pooled, "corr": corr}).dropna()
    df2 = df2[df2["ret"] != 0]
    df2["q"] = pd.qcut(df2["corr"], 4, labels=False)
    print(f"{'corr quartile':<16}{'n':>8}{'mean_bp':>9}{'sharpe':>9}{'HAC_t':>8}")
    for q in range(4):
        sub = df2[df2["q"] == q]["ret"]
        lo = df2[df2["q"] == q]["corr"].min(); hi = df2[df2["q"] == q]["corr"].max()
        print(f"Q{q} ({lo:.2f}-{hi:.2f})".ljust(16) +
              f"{len(sub):>8}{sub.mean()*1e4:>8.2f}b{ann_sharpe(sub):>9.3f}{sig.mean_tstat(sub):>8.2f}")

    # de-gross overlay: scale all positions by 0.5 when causal corr in top quartile
    qr = expanding_quartile_rank(corr)
    mult = pd.Series(1.0, index=corr.index); mult[qr >= 3] = 0.5
    ov_all = {}
    for s in data:
        pos_ov = pos_all[s] * mult.reindex(pos_all[s].index).fillna(1.0)
        turn = pos_ov.diff().abs().fillna(pos_ov.abs())
        ov_all[s] = (pos_ov * fwd_all[s] - turn * cost).fillna(0.0)
    ov = pd.DataFrame(ov_all).mean(axis=1)
    cut = oos_cutoff(pooled.index)
    print()
    for label, mask in [("FULL", slice(None)), ("IS ", pooled.index < cut), ("OOS", pooled.index >= cut)]:
        b = pooled.loc[mask] if label != "FULL" else pooled
        o = ov.loc[mask] if label != "FULL" else ov
        print(f"{label}  baseline {ann_sharpe(b[b!=0]):+.3f}   corr-degross {ann_sharpe(o[o!=0]):+.3f}   "
              f"delta {ann_sharpe(o[o!=0])-ann_sharpe(b[b!=0]):+.3f}")
    oosd = (ov - pooled)[pooled.index >= cut]; oosd = oosd[pooled[pooled.index >= cut] != 0]
    t = sig.mean_tstat(oosd)
    print(f"\nOOS overlay-minus-baseline: HAC t={t:.2f} p={sig.normal_two_sided_p(t):.3f}")


if __name__ == "__main__":
    main()
