"""R24: Per-asset TSMOM edge scan across the full 11-asset universe.

All prior work used only BTC/ETH/SOL. Eight additional assets are cached:
ADA, AVAX, BNB, DOGE, DOT, LINK, LTC, XRP. Question: does the deployed
TSMOM config (lb=720, vw=336, target_vol=0.20, max_lev=1.0, rebalance=24)
earn a robust edge on any of these — and should the live book's universe be
widened? Memory flags universe-widening as previously refuted; re-test here
with stricter OOS discipline on the current dataset.

Criterion for adding an asset: p<0.05 (HAC) AND OOS Sharpe > 0.5 (above the
OOS Sharpe discount expected for a backtest-period-selected edge).

Run: .venv/bin/python3 analysis/research/research_universe_scan.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _harness import validated_params, ann_sharpe, oos_cutoff, sig, ROOT
from data.csv_loader import load_ohlcv_csv
from strategy.tsmom import tsmom_net_returns, backtest_tsmom

ALL_SYMBOLS = {
    "BTC": "BTC_USDT_USDT_1h.csv",
    "ETH": "ETH_USDT_USDT_1h.csv",
    "SOL": "SOL_USDT_USDT_1h.csv",
    "ADA": "ADA_USDT_USDT_1h.csv",
    "AVAX": "AVAX_USDT_USDT_1h.csv",
    "BNB": "BNB_USDT_USDT_1h.csv",
    "DOGE": "DOGE_USDT_USDT_1h.csv",
    "DOT": "DOT_USDT_USDT_1h.csv",
    "LINK": "LINK_USDT_USDT_1h.csv",
    "LTC": "LTC_USDT_USDT_1h.csv",
    "XRP": "XRP_USDT_USDT_1h.csv",
}
CACHE = ROOT / "data" / "cache"


def main():
    p = validated_params()
    print("=== R24: Per-asset TSMOM edge scan (full 11-asset universe) ===\n")
    print(f"{'sym':>5}{'n_bars':>8}{'span_yr':>9}{'FULL':>8}{'IS':>8}{'OOS':>8}{'HAC_t':>8}{'p':>8}  add?")
    results = []
    for sym, fname in ALL_SYMBOLS.items():
        try:
            df = load_ohlcv_csv(CACHE / fname)
        except Exception as e:
            print(f"  {sym:>5}  LOAD ERROR: {e}"); continue
        net = tsmom_net_returns(df, p)
        cut = oos_cutoff(net.index)
        a = net[net != 0]
        isr = net[(net.index < cut) & (net != 0)]
        oosr = net[(net.index >= cut) & (net != 0)]
        full_sh = ann_sharpe(a)
        is_sh = ann_sharpe(isr)
        oos_sh = ann_sharpe(oosr)
        t = sig.mean_tstat(a)
        pv = sig.normal_two_sided_p(t)
        span = len(df) / (24 * 365)
        add = "YES" if pv < 0.05 and oos_sh > 0.5 else "no"
        results.append((sym, pv, oos_sh, add))
        print(f"  {sym:>5}{len(df):>8}{span:>9.2f}{full_sh:>8.3f}{is_sh:>8.3f}{oos_sh:>8.3f}"
              f"{t:>8.2f}{pv:>8.3f}  {add}")

    # Bonferroni-correct for 11 tests (sig threshold = 0.05/11 = 0.0045)
    print(f"\nBonferroni-corrected threshold: p < {0.05/11:.4f}")
    sig_assets = [(s, p, o) for s, p, o, a in results if p < 0.05/11 and o > 0.5]
    print(f"Assets passing strict criterion: {[s for s,_,_ in sig_assets] or 'none'}")
    print("\nOOS Sharpe ranking:")
    for sym, pv, oos_sh, add in sorted(results, key=lambda x: -x[2]):
        print(f"  {sym:>5}  OOS {oos_sh:+.3f}  p={pv:.3f}  {'** CANDIDATE **' if add=='YES' else ''}")


if __name__ == "__main__":
    main()
