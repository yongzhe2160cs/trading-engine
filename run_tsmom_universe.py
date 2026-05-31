#!/usr/bin/env python3
"""
Does widening the universe strengthen TSMOM?  —  a rigorous, leak-free study.

The textbook claim (Moskowitz-Ooi-Pedersen 2012) is that TSMOM's edge is a
*diversification* effect: pool many independently vol-targeted assets and
imperfect correlation lifts the portfolio Sharpe (and the t-stat) above any
single name. The project's TSMOM survivor was packaged as a 3-major book
(BTC/ETH/SOL) that clears |t|>=2 at 12 folds but only borderline on the sign
test. The obvious "fix" is more assets. This runner tests that claim honestly.

It evaluates three book constructions on a configurable crypto universe, each
judged by the project's two significance bars over walk-forward folds:
  1. across-fold t-ratio on per-fold Sharpe (edge_gate statistic, bar |t|>=2), and
  2. a binomial SIGN TEST on per-fold returns (robust to Sharpe variance).

Book constructions:
  * all          — every asset, equal weight, every fold (the naive pool).
  * filtered     — LEAK-FREE: each fold trades only assets whose TSMOM Sharpe
                   over the *prior* bars was positive (drop the momentum-negative
                   names using past data only — no hindsight selection).
  * majors       — the incumbent BTC/ETH/SOL book, for comparison.

It also contrasts a single lookback against a multi-horizon blend
(TsmomParams.lookbacks) to see whether blending helps at the portfolio level.

Data: download the wider universe first (keyless Binance mirror):
  python3 -m data.download_binance --symbols BTCUSDT ETHUSDT SOLUSDT BNBUSDT \
      XRPUSDT ADAUSDT DOGEUSDT LTCUSDT LINKUSDT DOTUSDT AVAXUSDT --start 2021-01-01
Run:
  python3 run_tsmom_universe.py --dir data/cache --folds 12
"""
from __future__ import annotations
import argparse
import math
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import pandas as pd

from config.settings import TIMEFRAME, TAKER_FEE_BPS, SLIPPAGE_BPS
from data.csv_loader import load_multiple_csv
from strategy.tsmom import TsmomParams, tsmom_net_returns
from analysis.edge_gate import fold_count_arg, validate_folds

# Wider liquid-perp universe (perp-label cache names). All have 1h history to
# 2021-01-01 on the Binance public mirror.
UNIVERSE = [
    "BTC_USDT_USDT", "ETH_USDT_USDT", "SOL_USDT_USDT", "BNB_USDT_USDT",
    "XRP_USDT_USDT", "ADA_USDT_USDT", "DOGE_USDT_USDT", "LTC_USDT_USDT",
    "LINK_USDT_USDT", "DOT_USDT_USDT", "AVAX_USDT_USDT",
]
MAJORS = ["BTC_USDT_USDT", "ETH_USDT_USDT", "SOL_USDT_USDT"]

# A fold whose chosen book is empty falls back to the full universe; a leg needs
# this many in-market bars before its past Sharpe is trusted for filtering.
MIN_PAST_BARS = 2000


def common_index(data):
    idx = None
    for df in data.values():
        idx = df.index if idx is None else idx.intersection(df.index)
    return idx


def sharpe(net: pd.Series, ann: int) -> float:
    if not isinstance(ann, int) or isinstance(ann, bool) or ann <= 0:
        raise ValueError("ann must be a positive integer")
    if not np.isfinite(net).all():
        raise ValueError("return series must be finite")
    a = net[net != 0]
    if len(a) < 2 or a.std(ddof=0) == 0:
        return 0.0
    return float(a.mean() / a.std(ddof=0) * math.sqrt(ann))


def tstat(sh: list[float]) -> tuple[float, float]:
    if any(not math.isfinite(value) for value in sh):
        raise ValueError("Sharpe values must be finite")
    if not sh:
        return 0.0, 0.0
    mean = st.mean(sh)
    sd = st.pstdev(sh) if len(sh) > 1 else 0.0
    return mean, (mean / (sd / math.sqrt(len(sh))) if sd > 0 else 0.0)


def sign_test(rets: list[float]) -> tuple[int, int, float]:
    if any(not math.isfinite(value) for value in rets):
        raise ValueError("return values must be finite")
    n = len(rets)
    k = sum(1 for r in rets if r > 0)
    p = sum(math.comb(n, j) for j in range(k, n + 1)) / (2 ** n) if n else 1.0
    return k, n, p


def book_walkforward(nets, idx, folds, ann, select):
    """Per-fold portfolio Sharpe/return for an equal-weight book whose members
    are chosen by `select(past_index) -> list[symbol]` using only prior bars."""
    folds = validate_folds(folds)
    b = [int(len(idx) * k / folds) for k in range(folds + 1)]
    sh, rets, sizes = [], [], []
    for i in range(folds):
        win = idx[b[i]:b[i + 1]]
        chosen = select(idx[:b[i]]) or list(nets.keys())
        frame = pd.DataFrame({s: nets[s].loc[win] for s in chosen}).dropna(how="any")
        if frame.empty:
            continue
        port = frame.mean(axis=1)
        sh.append(sharpe(port, ann))
        rets.append(float((1.0 + port).cumprod().iloc[-1] - 1.0))
        sizes.append(len(chosen))
    return sh, rets, sizes


def report_book(name, nets, idx, folds, ann, select):
    sh, rets, sizes = book_walkforward(nets, idx, folds, ann, select)
    mean, t = tstat(sh)
    k, n, p = sign_test(rets)
    avg_univ = st.mean(sizes) if sizes else 0
    flag = "PASS" if abs(t) >= 2 else "fail"
    print(f"  {name:<26} t={t:+.2f} [{flag}]  mean_fold_sharpe={mean:+.2f}  "
          f"sign={k}/{n} p={p:.3f}  avg_universe={avg_univ:.1f}")


def per_asset_table(data, params, folds, ann, fee, slip):
    """Which names actually carry momentum: full-period + walk-forward t-stat."""
    folds = validate_folds(folds)
    print("\n  per-asset edge (single lookback, walk-forward t over folds):")
    print(f"  {'asset':<16} {'full_sharpe':>11} {'full_ret':>9} {'wf_t':>6} {'pos':>5}")
    for sym, df in data.items():
        net = tsmom_net_returns(df, params, fee, slip)
        full_sh = sharpe(net, ann)
        full_ret = float((1.0 + net).cumprod().iloc[-1] - 1.0)
        b = [int(len(df) * k / folds) for k in range(folds + 1)]
        fold_sh = [sharpe(net.iloc[b[i]:b[i + 1]], ann) for i in range(folds)]
        fold_sh = [s for s in fold_sh if s != 0.0]
        _, t = tstat(fold_sh)
        pos = sum(1 for s in fold_sh if s > 0)
        print(f"  {sym:<16} {full_sh:>+11.2f} {full_ret*100:>+8.0f}% "
              f"{t:>+6.2f} {pos:>3}/{len(fold_sh)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/cache")
    ap.add_argument("--symbols", nargs="+", default=UNIVERSE)
    ap.add_argument("--timeframe", default=TIMEFRAME)
    ap.add_argument("--folds", type=fold_count_arg, default=12)
    ap.add_argument("--fee_bps", type=float, default=TAKER_FEE_BPS)
    ap.add_argument("--slippage_bps", type=float, default=float(SLIPPAGE_BPS))
    args = ap.parse_args()

    data = load_multiple_csv(args.dir, args.symbols, args.timeframe)
    if len(data) < 2:
        print("Need >=2 assets. Download the universe first (see module docstring).")
        return 1
    idx = common_index(data)
    ann = 24 * 365

    configs = {
        "single lb=720":        TsmomParams(lookback=720, vol_window=336),
        "blend(168,336,720)":   TsmomParams(lookbacks=(168, 336, 720), vol_window=336),
    }

    print(f"\nTSMOM UNIVERSE STUDY — {len(data)} assets, {len(idx)} common bars, "
          f"{args.folds} folds\n" + "=" * 84)
    per_asset_table(data, configs["single lb=720"], args.folds, ann,
                    args.fee_bps, args.slippage_bps)

    majors = [s for s in MAJORS if s in data]

    def past_positive(past, nets):
        if len(past) < MIN_PAST_BARS:
            return list(nets.keys())
        return [s for s in nets.keys() if sharpe(nets[s].loc[past], ann) > 0]

    for cfg_name, p in configs.items():
        nets = {s: tsmom_net_returns(df, p, args.fee_bps, args.slippage_bps)
                for s, df in data.items()}
        print(f"\nconfig {cfg_name}")
        print("-" * 84)
        report_book("all (naive pool)", nets, idx, args.folds, ann,
                    lambda past: list(nets.keys()))
        report_book("filtered (leak-free)", nets, idx, args.folds, ann,
                    lambda past, nets=nets: past_positive(past, nets))
        report_book("majors (BTC/ETH/SOL)", nets, idx, args.folds, ann,
                    lambda past: majors)

    print("\n" + "=" * 84)
    print("Read: if 'all' does not beat 'majors', the textbook 'more assets'\n"
          "diversification claim fails on this crypto universe — the altcoins are\n"
          "momentum-heterogeneous (some mean-revert) and dilute the edge. The\n"
          "leak-free filter is the disciplined test that this is structural, not luck.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
