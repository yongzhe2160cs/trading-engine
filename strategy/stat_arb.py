"""
BTC-ETH Statistical Arbitrage via a Kalman-filtered dynamic hedge ratio.

ETH and BTC are tightly correlated. We model the relationship between their log
prices with a state-space model whose hidden state is a slowly-drifting hedge
ratio (beta) and intercept (alpha):

    log(ETH_t) = beta_t * log(BTC_t) + alpha_t + eps_t

A Kalman filter estimates (beta_t, alpha_t) online from past data only (no
look-ahead): each estimate at time t uses observations up to and including t. The
*spread* (one-step-ahead prediction error / innovation) is normalised by its
rolling standard deviation to form a z-score. When the z-score is extreme the
pair has diverged; we bet on mean-reversion:

    z >  entry_z  -> spread too high -> SHORT ETH / LONG BTC
    z < -entry_z  -> spread too low  -> LONG ETH / SHORT BTC
    |z| < exit_z  -> close

Position is dollar-neutral: for 1 unit of ETH notional we hold beta_t units of
BTC notional on the opposite side, so the book is (approximately) market-neutral
and profits from the spread reverting, not from BTC/ETH direction.

The Kalman implementation is a standard random-walk-coefficients regression
filter (cf. Chan, "Algorithmic Trading", Kalman pairs chapter). Dependency-light
(pure numpy) and fully causal.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class StatArbParams:
    """Configuration for the BTC-ETH Kalman statistical-arbitrage strategy.

    A Kalman filter tracks a dynamic hedge ratio; the standardised innovation
    (z-score) drives dollar-neutral mean-reversion entries and exits. (Refuted
    on real 1h data — see results/STATARB_FINDINGS.md.)

    Attributes:
        entry_z: Open a position when ``|z| >= entry_z``.
        exit_z: Close when ``|z| <= exit_z``.
        stop_z: Hard stop — bail when ``|z| >= stop_z`` (divergence widening).
        delta: State-transition covariance scale (coefficient drift speed).
            Small values keep the hedge ratio slow so the mean-reverting spread
            stays in the innovation rather than being absorbed by a fast-drifting
            intercept; 1e-6 is the tuned sweet spot.
        obs_cov: Observation-noise variance (the Kalman ``R``).
        z_window: Rolling window used to standardise the innovation.
        warmup: Bars to let the filter converge before trading.
        fee_bps: Taker fee per leg per fill, in bps.
        slippage_bps: Slippage per leg per fill, in bps.
        n_legs: Number of legs (ETH + BTC = 2).
    """
    entry_z: float = 2.0        # open when |z| >= this
    exit_z: float = 0.5         # close when |z| <= this
    stop_z: float = 4.0         # hard stop: bail if |z| >= this (divergence widening)
    delta: float = 1e-6         # state-transition covariance scale (coeff drift speed).
                                # Small => hedge ratio drifts slowly, so the mean-
                                # reverting spread stays in the innovation instead of
                                # being absorbed by a fast-drifting intercept (which
                                # would leave near-zero, untradeable innovations).
                                # 1e-6 keeps beta recovery intact while giving robust
                                # z-score excursions; 1e-4 over-adapts, 1e-7 starts to
                                # corrupt the hedge-ratio estimate.
    obs_cov: float = 1e-3       # observation noise variance R
    z_window: int = 100         # rolling window to standardise the innovation
    warmup: int = 200           # bars to let the filter converge before trading
    fee_bps: float = 5.5        # taker fee per leg per fill
    slippage_bps: float = 2.0   # per leg per fill
    n_legs: int = 2             # ETH + BTC


def kalman_hedge(y: np.ndarray, x: np.ndarray,
                 delta: float = 1e-6, obs_cov: float = 1e-3):
    """
    Online Kalman filter for the dynamic regression  y_t = beta_t*x_t + alpha_t.

    State = [beta, alpha]; random-walk transition with covariance
    Wt = delta/(1-delta) * I. Returns (beta, alpha, innovation, innov_var) arrays,
    each length len(y), all computed causally (estimate at t uses data <= t).
    """
    n = len(y)
    beta = np.zeros(n)
    alpha = np.zeros(n)
    e = np.zeros(n)       # innovation (prediction error)
    q = np.zeros(n)       # innovation variance

    theta = np.zeros(2)   # state mean [beta, alpha]
    P = np.zeros((2, 2))  # state covariance
    Wt = delta / (1.0 - delta) * np.eye(2)
    R = obs_cov

    for t in range(n):
        F = np.array([x[t], 1.0])     # observation matrix [x_t, 1]
        P_pred = P + Wt               # predict (theta unchanged: random walk)
        y_hat = F @ theta
        q_t = F @ P_pred @ F + R
        e_t = y[t] - y_hat
        K = (P_pred @ F) / q_t        # Kalman gain
        theta = theta + K * e_t
        P = P_pred - np.outer(K, F @ P_pred)

        beta[t] = theta[0]
        alpha[t] = theta[1]
        e[t] = e_t
        q[t] = q_t

    return beta, alpha, e, q


def stat_arb_signals(btc: pd.Series, eth: pd.Series,
                     params: StatArbParams | None = None) -> pd.DataFrame:
    """
    Compute the Kalman hedge ratio, spread z-score, and mean-reversion signal.

    Inputs are aligned close-price Series (same index). Returns a DataFrame:
        beta, alpha : filtered hedge ratio / intercept
        spread      : innovation (prediction error)
        zscore      : standardised innovation (rolling)
        position    : signed ETH-leg exposure (+1 long ETH / -1 short ETH / 0),
                      decided at close of bar t (apply to t->t+1 return)
    """
    p = params or StatArbParams()
    idx = btc.index
    lx = np.log(btc.to_numpy(dtype=float))
    ly = np.log(eth.to_numpy(dtype=float))

    beta, alpha, e, q = kalman_hedge(ly, lx, delta=p.delta, obs_cov=p.obs_cov)

    spread = pd.Series(e, index=idx)
    mu = spread.rolling(p.z_window, min_periods=p.z_window // 2).mean()
    sd = spread.rolling(p.z_window, min_periods=p.z_window // 2).std(ddof=0)
    z = ((spread - mu) / sd.replace(0, np.nan)).fillna(0.0)

    zv = z.to_numpy()
    pos = np.zeros(len(zv))
    cur = 0
    for t in range(len(zv)):
        if t < p.warmup:
            continue
        zt = zv[t]
        if cur == 0:
            if zt >= p.entry_z:
                cur = -1            # spread high -> short ETH
            elif zt <= -p.entry_z:
                cur = 1             # spread low -> long ETH
        else:
            if abs(zt) <= p.exit_z or abs(zt) >= p.stop_z:
                cur = 0
        pos[t] = cur

    return pd.DataFrame(
        {"beta": beta, "alpha": alpha, "spread": e, "zscore": zv, "position": pos},
        index=idx,
    )


def backtest_stat_arb(btc: pd.Series, eth: pd.Series,
                      params: StatArbParams | None = None,
                      initial_equity: float = 10_000.0) -> dict:
    """
    Backtest the dollar-neutral BTC-ETH pair on close-to-close returns.

    The position (decided at close of t) earns, over t->t+1:
        pos * (eth_ret - beta_t * btc_ret)
    i.e. long the ETH leg and short beta units of the BTC leg (or vice-versa).
    This is the spread return; it is ~market-neutral by construction. Costs are
    charged on turnover of *both* legs each time the position changes.
    """
    p = params or StatArbParams()
    sig = stat_arb_signals(btc, eth, p)

    eth_ret = eth.pct_change().shift(-1)      # t->t+1 return, aligned to decision bar
    btc_ret = btc.pct_change().shift(-1)
    beta = sig["beta"]
    pos = sig["position"]

    spread_ret = eth_ret - beta * btc_ret
    gross = pos * spread_ret

    per_fill = (p.fee_bps + p.slippage_bps) / 10_000.0
    eth_turn = pos.diff().abs().fillna(pos.abs())
    btc_turn = (pos * beta).diff().abs().fillna((pos * beta).abs())
    costs = (eth_turn + btc_turn) * per_fill

    net = (gross - costs).fillna(0.0)
    equity = initial_equity * (1.0 + net).cumprod()

    active = net[sig["position"] != 0]
    n_bars = int((sig["position"] != 0).sum())
    bars_per_year = _infer_bars_per_year(btc.index)
    mean = active.mean() if len(active) else 0.0
    std = active.std(ddof=0) if len(active) else 0.0
    sharpe = (mean / std * np.sqrt(bars_per_year)) if std > 0 else 0.0
    downside = active[active < 0].std(ddof=0) if len(active) else 0.0
    sortino = (mean / downside * np.sqrt(bars_per_year)) if downside > 0 else 0.0

    roll_max = equity.cummax()
    max_dd = float(((equity - roll_max) / roll_max).min()) if len(equity) else 0.0
    total_return = float(equity.iloc[-1] / initial_equity - 1.0) if len(equity) else 0.0
    years = max(len(btc) / bars_per_year, 1e-9)
    cagr = (1.0 + total_return) ** (1.0 / years) - 1.0 if total_return > -1 else -1.0

    opened = (pos != 0) & (pos.shift(1).fillna(0) == 0)

    return {
        "total_return": total_return,
        "cagr": cagr,
        "sharpe": float(sharpe),
        "sortino": float(sortino),
        "max_drawdown": max_dd,
        "calmar": float(cagr / abs(max_dd)) if max_dd < 0 else 0.0,
        "bars_in_market": n_bars,
        "total_bars": len(btc),
        "exposure": n_bars / len(btc) if len(btc) else 0.0,
        "n_trades": int(opened.sum()),
        "total_cost_drag": float(costs.sum()),
        "final_equity": float(equity.iloc[-1]) if len(equity) else initial_equity,
        "equity_curve": equity,
    }


def _infer_bars_per_year(index, fallback: int = 24 * 365) -> int:
    if not isinstance(index, pd.DatetimeIndex) or len(index) < 2:
        return fallback
    med = index.to_series().diff().dropna().median()
    hours = med.total_seconds() / 3600.0
    return int(round(24.0 / hours * 365)) if hours > 0 else fallback
