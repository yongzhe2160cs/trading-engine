"""R16: Adversarial robustness deep-dive of the R15 VRP tilt.

R15's VRP tilt had a striking OOS Sharpe (+2.38) but insignificant full-sample
(HAC t=1.52, p=0.127). Before dismissing or chasing it, settle it adversarially:
 1. Per-year Sharpe stability.
 2. Stationary-bootstrap Sharpe CI + P(Sharpe<=0).
 3. Is the OOS driven by a few days? (top-5 day PnL share.)
 4. Is it just disguised market beta? (regression on the equal-weight market.)
 5. Cost/turnover sanity.

Run: .venv/bin/python3 analysis/research/research_vrp_robustness.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _harness import load_data, ann_sharpe, oos_cutoff, sig, ROOT, BARS_PER_YEAR

DVOL = {"BTC/USDT:USDT": "BTC_dvol_1h.csv", "ETH/USDT:USDT": "ETH_dvol_1h.csv"}
COST = (5.5 + 5.0) / 1e4


def load_dvol(sym, index):
    d = pd.read_csv(ROOT / "data" / "cache" / DVOL[sym])
    d["ts"] = pd.to_datetime(d["timestamp"], unit="ms", utc=True)
    return (d.set_index("ts")["dvol_close"].sort_index() / 100.0).reindex(index, method="ffill")


def main():
    data = {s: df for s, df in load_data().items() if s in DVOL}
    print("=== R16: VRP tilt adversarial robustness ===\n")
    sleeves, mkt_parts = {}, {}
    for s, df in data.items():
        close = df["close"].astype(float)
        iv = load_dvol(s, close.index)
        rv = close.pct_change().rolling(168).std() * np.sqrt(BARS_PER_YEAR)
        vrp = iv - rv
        med = vrp.rolling(720).median()
        direction = np.sign(vrp - med).fillna(0.0)
        grid = pd.Series((np.arange(len(vrp)) % 24) == 0, index=vrp.index)
        pos = direction.where(grid).ffill().fillna(0.0); pos.iloc[:720] = 0.0
        fwd = close.shift(-1) / close - 1.0
        turn = pos.diff().abs().fillna(pos.abs())
        sleeves[s] = (pos * fwd - turn * COST).fillna(0.0)
        mkt_parts[s] = fwd
    sl = pd.DataFrame(sleeves).mean(axis=1)
    mkt = pd.DataFrame(mkt_parts).mean(axis=1)
    cut = oos_cutoff(sl.index)

    # 1. per-year
    print("1. Per-year Sharpe:")
    for y in sorted(set(sl.index.year)):
        sub = sl[(sl.index.year == y) & (sl != 0)]
        if len(sub) > 50:
            print(f"   {y}: Sharpe {ann_sharpe(sub):+.2f}  (n={len(sub)})")

    # 2. bootstrap CI full + OOS
    rep_full = sig.significance_report(sl[sl != 0].values, BARS_PER_YEAR, n_boot=2000)
    oos = sl[(sl.index >= cut) & (sl != 0)].values
    rep_oos = sig.significance_report(oos, BARS_PER_YEAR, n_boot=2000)
    print(f"\n2. FULL: Sharpe {rep_full['sharpe_ann']}  boot95 [{rep_full['boot_ci_low']},"
          f"{rep_full['boot_ci_high']}]  P(Sh<=0)={rep_full['boot_p_sharpe_le_0']}  nw_p={rep_full['nw_p']}")
    print(f"   OOS : Sharpe {rep_oos['sharpe_ann']}  boot95 [{rep_oos['boot_ci_low']},"
          f"{rep_oos['boot_ci_high']}]  P(Sh<=0)={rep_oos['boot_p_sharpe_le_0']}  nw_p={rep_oos['nw_p']}")

    # 3. OOS concentration: top-5 days' share of OOS PnL
    oos_ser = sl[sl.index >= cut]
    daily = oos_ser.groupby(oos_ser.index.floor("D")).sum()
    pos_pnl = daily[daily > 0].sum()
    top5 = daily.sort_values(ascending=False).head(5).sum()
    print(f"\n3. OOS PnL concentration: total {daily.sum()*100:+.2f}%  "
          f"top-5 days {top5*100:+.2f}%  (={top5/daily.sum()*100:.0f}% of net)")

    # 4. market-beta check: regress sleeve on market
    d = pd.DataFrame({"s": sl, "m": mkt})[sl != 0].dropna()
    rr = sig.newey_west_se_slope(d["m"].values, d["s"].values)
    print(f"\n4. Sleeve ~ market beta: {rr['slope']:+.3f} (t={rr['t']:.2f}, r2={rr['r2']:.3f}) "
          f"-> {'mostly market beta' if abs(rr['slope'])>0.3 else 'low market loading'}")
    # alpha after removing market
    resid = d["s"].values - rr["slope"] * d["m"].values
    print(f"   residual (market-neutral) Sharpe {ann_sharpe(resid):+.3f}  "
          f"HAC_t {sig.mean_tstat(resid):+.2f}")


if __name__ == "__main__":
    main()
