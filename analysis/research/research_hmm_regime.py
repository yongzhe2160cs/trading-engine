"""R3: HMM trend / mean-revert regime gating of TSMOM.

A 2-state Gaussian HMM is fit (Baum-Welch, pure numpy) on a trendiness
observable — Kaufman's efficiency ratio (|net move| / sum|moves|) over a
trailing window: high ER = trending, low ER = choppy/mean-reverting. The HMM is
fit on in-sample data ONLY; regime inference uses *forward filtering*
(P(state_t | obs_1..t)) so it is strictly causal (no smoothing look-ahead).

Overlay: trade TSMOM at full size when filtered P(trending) > 0.5, else flat
(and a softer continuous variant). Compare IS/OOS Sharpe vs the unconditional
TSMOM book.

Run: .venv/bin/python3 analysis/research/research_hmm_regime.py
"""

from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _harness import load_data, validated_params, ann_sharpe, oos_cutoff, sig
from strategy.tsmom import tsmom_signals

RNG = np.random.default_rng(0)


def efficiency_ratio(close: pd.Series, window: int) -> pd.Series:
    """Kaufman efficiency ratio over a trailing window (causal, in [0,1])."""
    direction = (close - close.shift(window)).abs()
    volatility = close.diff().abs().rolling(window).sum()
    return (direction / volatility).clip(0, 1)


def _gauss(x, mu, var):
    return np.exp(-0.5 * (x - mu) ** 2 / var) / np.sqrt(2 * np.pi * var)


def fit_hmm_2state(obs, n_iter=50, seed=0):
    """Baum-Welch for a 2-state 1-D Gaussian HMM. Returns params dict."""
    rng = np.random.default_rng(seed)
    x = np.asarray(obs, float)
    n = len(x)
    # init: split by median
    med = np.median(x)
    mu = np.array([x[x <= med].mean(), x[x > med].mean()])
    var = np.array([x.var(), x.var()]) + 1e-6
    A = np.array([[0.95, 0.05], [0.05, 0.95]])
    pi = np.array([0.5, 0.5])
    prev_ll = -np.inf
    for _ in range(n_iter):
        B = np.column_stack([_gauss(x, mu[k], var[k]) for k in range(2)]) + 1e-300
        # forward-backward with scaling
        alpha = np.zeros((n, 2))
        c = np.zeros(n)
        alpha[0] = pi * B[0]
        c[0] = alpha[0].sum()
        alpha[0] /= c[0]
        for t in range(1, n):
            alpha[t] = (alpha[t - 1] @ A) * B[t]
            c[t] = alpha[t].sum()
            alpha[t] /= c[t]
        beta = np.zeros((n, 2))
        beta[-1] = 1.0
        for t in range(n - 2, -1, -1):
            beta[t] = (A @ (B[t + 1] * beta[t + 1])) / c[t + 1]
        gamma = alpha * beta
        gamma /= gamma.sum(1, keepdims=True)
        xi_sum = np.zeros((2, 2))
        for t in range(n - 1):
            denom = (alpha[t][:, None] * A * (B[t + 1] * beta[t + 1])[None, :]).sum()
            xi_sum += (alpha[t][:, None] * A * (B[t + 1] * beta[t + 1])[None, :]) / denom
        pi = gamma[0]
        A = xi_sum / xi_sum.sum(1, keepdims=True)
        for k in range(2):
            w = gamma[:, k]
            mu[k] = (w * x).sum() / w.sum()
            var[k] = (w * (x - mu[k]) ** 2).sum() / w.sum() + 1e-6
        ll = np.log(c).sum()
        if abs(ll - prev_ll) < 1e-4:
            break
        prev_ll = ll
    trend_state = int(np.argmax(mu))  # higher ER mean = trending
    return {"mu": mu, "var": var, "A": A, "pi": pi, "trend_state": trend_state}


def filter_prob(obs, hmm):
    """Causal forward-filtered P(trend_state | obs_1..t) for each t."""
    x = np.asarray(obs, float)
    n = len(x)
    mu, var, A, pi = hmm["mu"], hmm["var"], hmm["A"], hmm["pi"]
    B = np.column_stack([_gauss(x, mu[k], var[k]) for k in range(2)]) + 1e-300
    alpha = np.zeros((n, 2))
    a = pi * B[0]
    alpha[0] = a / a.sum()
    for t in range(1, n):
        a = (alpha[t - 1] @ A) * B[t]
        alpha[t] = a / a.sum()
    return alpha[:, hmm["trend_state"]]


def main():
    data = load_data()
    p = validated_params()
    cost = (5.5 + 5.0) / 1e4
    ER_WIN = 48
    print(f"=== R3: HMM trend/mean-revert gating (ER window={ER_WIN}) ===\n")

    base_all, hard_all, soft_all = {}, {}, {}
    for s, df in data.items():
        close = df["close"].astype(float)
        sg = tsmom_signals(df, p)
        pos = sg["position"]
        fwd = close.shift(-1) / close - 1.0
        er = efficiency_ratio(close, ER_WIN)
        valid = er.dropna()
        cut = oos_cutoff(df.index)
        # fit on IS only
        is_obs = valid[valid.index < cut].values
        hmm = fit_hmm_2state(is_obs, seed=0)
        # causal filtered prob over the FULL valid series
        ptrend = pd.Series(filter_prob(valid.values, hmm), index=valid.index)
        ptrend = ptrend.reindex(df.index).ffill().fillna(0.0)

        def net_of(pp):
            turn = pp.diff().abs().fillna(pp.abs())
            return (pp * fwd - turn * cost).fillna(0.0)

        base_all[s] = net_of(pos)
        hard_all[s] = net_of(pos.where(ptrend > 0.5, 0.0))  # gate: flat if not trending
        soft_all[s] = net_of(pos * ptrend)  # scale by P(trend)
        # report state separation
        tr = ptrend > 0.5
        print(
            f"{s}: trend_state mu={hmm['mu'][hmm['trend_state']]:.3f} "
            f"other mu={hmm['mu'][1-hmm['trend_state']]:.3f}  "
            f"frac-trending={tr.mean():.2f}"
        )

    base = pd.DataFrame(base_all).mean(axis=1)
    hard = pd.DataFrame(hard_all).mean(axis=1)
    soft = pd.DataFrame(soft_all).mean(axis=1)
    cut = oos_cutoff(base.index)
    print()
    for label, mask in [
        ("FULL", slice(None)),
        ("IS ", base.index < cut),
        ("OOS", base.index >= cut),
    ]:
        b = base.loc[mask] if label != "FULL" else base
        h = hard.loc[mask] if label != "FULL" else hard
        sft = soft.loc[mask] if label != "FULL" else soft
        print(
            f"{label}  baseline {ann_sharpe(b[b!=0]):+.3f}   "
            f"HMM-gate {ann_sharpe(h[h!=0]):+.3f}   "
            f"HMM-soft {ann_sharpe(sft[sft!=0]):+.3f}"
        )
    # OOS significance of soft-overlay delta
    oosd = (soft - base)[base.index >= cut]
    oosd = oosd[base[base.index >= cut] != 0]
    t = sig.mean_tstat(oosd)
    print(f"\nOOS soft-overlay minus baseline: HAC t={t:.2f} p={sig.normal_two_sided_p(t):.3f}")


if __name__ == "__main__":
    main()
