"""R4: Session (overnight vs intraday) momentum.

Crypto trades 24/7, but participation rotates across UTC sessions:
  Asia   00:00-08:00,  Europe 08:00-16:00,  US 16:00-00:00.
Two questions:
 (A) Does a session's return predict the NEXT session's return (continuation or
     reversal), per HAC regression?
 (B) Is there a tradable standalone session-momentum signal, OOS-validated?
Also splits the validated TSMOM book's hourly net returns by session to see if
its edge is concentrated in any session.

Run: .venv/bin/python3 analysis/research/research_session_momentum.py
"""

from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _harness import load_data, validated_params, ann_sharpe, oos_cutoff, sig
from strategy.tsmom import tsmom_net_returns

SESSIONS = {"ASIA": (0, 8), "EU": (8, 16), "US": (16, 24)}


def session_of(hour):
    for nm, (a, b) in SESSIONS.items():
        if a <= hour < b:
            return nm
    return "US"


def session_returns(close: pd.Series) -> pd.DataFrame:
    """8h session log-ish simple returns: close at session end / close at start-1."""
    h = close.index.hour
    sess = pd.Series([session_of(x) for x in h], index=close.index)
    # group by (date, session) — session return = last close / prev session last close
    key = close.index.floor("8h")  # 3 blocks/day aligned to 0,8,16
    grp = close.groupby(key).last()
    ret = grp / grp.shift(1) - 1.0
    sblock = pd.Series([session_of(t.hour) for t in grp.index], index=grp.index)
    return pd.DataFrame({"close": grp, "ret": ret, "sess": sblock})


def main():
    data = load_data()
    p = validated_params()
    print("=== R4: Session momentum (Asia/EU/US UTC) ===\n")

    # (A) session -> next session prediction, pooled across assets
    print("(A) Predict next-session return from this-session return (HAC), pooled:")
    print(f"{'this_sess':>10}{'n':>8}{'beta':>10}{'HAC_t':>8}{'p':>8}")
    blocks = {}
    for s, df in data.items():
        blocks[s] = session_returns(df["close"].astype(float))
    # pool by this-session label
    for this_s in ["ASIA", "EU", "US"]:
        xs, ys = [], []
        for s, b in blocks.items():
            r = b["ret"]
            nxt = r.shift(-1)
            mask = (b["sess"] == this_s) & r.notna() & nxt.notna()
            xs.append(r[mask].values)
            ys.append(nxt[mask].values)
        x = np.concatenate(xs)
        y = np.concatenate(ys)
        rr = sig.newey_west_se_slope(x, y)
        print(
            f"{this_s:>10}{len(x):>8}{rr['slope']:>10.4f}{rr['t']:>8.2f}"
            f"{sig.normal_two_sided_p(rr['t']):>8.3f}"
        )

    # also same-session-next-day autocorrelation
    print("\n   same-session next-DAY return autocorrelation (HAC):")
    for this_s in ["ASIA", "EU", "US"]:
        xs, ys = [], []
        for s, b in blocks.items():
            sub = b[b["sess"] == this_s]["ret"]
            xs.append(sub.shift(1).values[1:])
            ys.append(sub.values[1:])
        x = np.concatenate(xs)
        y = np.concatenate(ys)
        m = np.isfinite(x) & np.isfinite(y)
        x, y = x[m], y[m]
        rr = sig.newey_west_se_slope(x, y)
        print(
            f"{this_s:>10}{len(x):>8}{rr['slope']:>10.4f}{rr['t']:>8.2f}"
            f"{sig.normal_two_sided_p(rr['t']):>8.3f}"
        )

    # (B) split validated TSMOM net returns by session of the bar
    print("\n(B) Validated TSMOM book hourly net-return Sharpe by session:")
    nets = {s: tsmom_net_returns(df, p) for s, df in data.items()}
    pooled = pd.DataFrame(nets).mean(axis=1)
    for nm in ["ASIA", "EU", "US"]:
        mask = pd.Series([session_of(t.hour) == nm for t in pooled.index], index=pooled.index)
        sub = pooled[mask & (pooled != 0)]
        t = sig.mean_tstat(sub)
        print(
            f"   {nm:>5}  n={len(sub):>6}  Sharpe {ann_sharpe(sub):+.3f}  "
            f"mean {sub.mean()*1e4:+.3f}bp  HAC_t {t:+.2f}"
        )

    # (C) tradable: trade next session in the direction of the prior session, OOS
    print("\n(C) Tradable session-momentum (long next 8h if prior session up), per asset:")
    cost = (5.5 + 5.0) / 1e4
    for s, b in blocks.items():
        r = b["ret"]
        sigpos = np.sign(r.shift(1)).fillna(0.0)  # follow prior session
        fwd = r  # this block's return
        turn = sigpos.diff().abs().fillna(sigpos.abs())
        net = (sigpos * fwd - turn * cost).fillna(0.0)
        cut = oos_cutoff(net.index)
        isr = net[(net.index < cut) & (net != 0)]
        oosr = net[(net.index >= cut) & (net != 0)]
        # session blocks are 8h -> 3*365/yr
        bpy = 3 * 365

        def sh(x):
            return sig.annualised_sharpe(x, bpy)

        print(f"   {s:<14} IS {sh(isr):+.3f}  OOS {sh(oosr):+.3f}")


if __name__ == "__main__":
    main()


def asia_reversal_test():
    """The strongest R4 signal: same-session next-day reversal, strongest in
    ASIA (HAC t=-3.88). Test the tradable contrarian: at the start of each
    session block, take -sign(prior same-session return), hold 8h. Net of cost,
    per-year, OOS."""
    data = load_data()
    cost = (5.5 + 5.0) / 1e4
    bpy = 3 * 365

    def sh(x):
        return sig.annualised_sharpe(x, bpy)

    print("\n=== Same-session next-day CONTRARIAN (short if prior same-session up) ===")
    for s, df in data.items():
        b = session_returns(df["close"].astype(float))
        for target in ["ASIA", "EU", "US"]:
            sub = b[b["sess"] == target].copy()
            r = sub["ret"]
            pos = -np.sign(r.shift(1)).fillna(0.0)
            turn = pos.diff().abs().fillna(pos.abs())
            net = (pos * r - turn * cost).fillna(0.0)
            gross = (pos * r).fillna(0.0)
            cut = oos_cutoff(net.index)
            isr = net[(net.index < cut) & (net != 0)]
            oosr = net[(net.index >= cut) & (net != 0)]
            g = gross[gross != 0]
            yrs = {
                y: sh(net[(net.index.year == y) & (net != 0)]) for y in sorted(set(net.index.year))
            }
            ys = " ".join(f"{y}:{v:+.1f}" for y, v in yrs.items())
            print(
                f"{s.split('/')[0]:>4} {target:<5} GROSS {sh(g):+.2f}  net IS {sh(isr):+.2f}  "
                f"OOS {sh(oosr):+.2f} | {ys}"
            )
        print()


if __name__ == "__main__":
    asia_reversal_test()
