"""
Regime classifier — a slow, hysteretic crisis gate for TSMOM ↔ cash.

See ``docs/design_regime.md`` for the full spec and, crucially, for *why this is
the only defensible shape*. The project already refuted naive regime gating
(memory ``session8_alpha_combinations``, R3): a 2-state HMM on a 48h efficiency
ratio HALVED in-sample Sharpe (1.54→0.92, OOS −3.08) because a fast regime filter
flattens the book during chop *inside* an intact 720h trend. And R1/R5 showed
inverse-vol sizing already absorbs vol-level and vol-of-vol regime effects.

So this gate is built around three hard conditions, each a response to that
failure:

  1. **Horizon-matched.** The state changes on the trade's timescale, not faster:
     a slow ``w_health`` window (≥ the TSMOM lookback) plus a ``persist``
     hysteresis counter so it cannot flicker inside a trend.
  2. **Orthogonal to vol-targeting.** It keys on *negative book trend health*
     (the strategy's own equity rolling over) AND *correlation clustering* (ρ̄→1,
     diversification failing) — the "momentum crash" regime, NOT high vol.
  3. **Cash only as a tail control.** A deadband (re-entry needs a clearly better
     reading than ejection) plus conservative thresholds keep RISK_OFF rare
     (target ≲ 15% of bars); > ~20% means it has reverted to a chop-timer and
     should be treated as a design failure (checked in validation, not here).

Rule-based, **not** an HMM — the HMM's latent-state inference is exactly what made
R3 flicker. The persistence here is *explicit* (a counter), so it is auditable.

Output is a ``{0,1}`` gate Series that drops straight into the ensemble as a hard
risk gate: ``ensemble.Component(name="regime", kind="modulating", series=gate,
is_gate=True)``. It multiplies the whole book to cash; it never changes any
sleeve's direction or relative size. Pure numpy/pandas, causal, no persisted
state — a daemon restart recomputes it identically.

Honest prior: given R3 and "vol-targeting already absorbs regimes", this gate may
*still* fail the 6-month OOS holdout. It must demonstrate a max-DD / Calmar
improvement net of the cash drag before shipping, and ships OFF by default.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = [
    "RegimeParams",
    "book_trend_health",
    "avg_pairwise_corr",
    "regime_gate",
    "regime_diagnostics",
]

BARS_PER_YEAR = 24 * 365


@dataclass
class RegimeParams:
    """Crisis-gate configuration.

    Defaults keep RISK_OFF rare and horizon-matched to the deployable TSMOM
    config (720h lookback, daily rebalance). ``h_off < h_on`` and
    ``rho_on < rho_off`` create the deadband that prevents chattering.

    Attributes:
        w_health: window (bars) for the rolling book-Sharpe trend-health read.
            Default 720 = the TSMOM lookback (horizon-matched).
        w_corr: window (bars) for the rolling average pairwise correlation.
        h_off: enter RISK_OFF when book trend health falls *below* this.
        h_on: return to RISK_ON when health rises *above* this (> h_off → deadband).
        rho_off: enter RISK_OFF only when avg pairwise corr exceeds this
            (diversification has failed).
        rho_on: a return-to-RISK_ON trigger when corr drops below this.
        persist: a trigger must hold this many *consecutive* bars before the
            state actually switches — the hysteresis that defeats R3-style flicker.
        dd_off: optional extra RISK_OFF condition — book drawdown below this
            (negative, e.g. −0.15). None = disabled.
        bars_per_year: for annualising the rolling Sharpe.
    """

    w_health: int = 720
    w_corr: int = 336
    h_off: float = -0.5
    h_on: float = 0.0
    rho_off: float = 0.75
    rho_on: float = 0.6
    persist: int = 72
    dd_off: float | None = None
    bars_per_year: int = BARS_PER_YEAR


def book_trend_health(
    sleeve_returns: pd.DataFrame, window: int, bars_per_year: int = BARS_PER_YEAR
) -> pd.Series:
    """Rolling annualised Sharpe of the equal-weight book — the most direct read
    of "is the trend edge currently present?".

    Trend-following crashes show up as a sustained *negative* book Sharpe: the
    strategy's own equity rolling over. Causal: a trailing ``window`` only.
    """
    book = sleeve_returns.mean(axis=1)
    mean = book.rolling(window).mean()
    std = book.rolling(window).std(ddof=0)
    sharpe = (mean / std) * np.sqrt(bars_per_year)
    return sharpe.replace([np.inf, -np.inf], np.nan)


def avg_pairwise_corr(sleeve_returns: pd.DataFrame, window: int) -> pd.Series:
    """Rolling mean of the off-diagonal pairwise correlations of the sleeves.

    ρ̄ → 1 is the "diversification has failed" tell that accompanies crypto
    deleveraging cascades. With a single sleeve there are no pairs → returns 1.0
    (a lone book is, trivially, perfectly self-correlated). Causal trailing window.
    """
    cols = list(sleeve_returns.columns)
    k = len(cols)
    if k < 2:
        return pd.Series(1.0, index=sleeve_returns.index)
    pair_corrs = []
    for a in range(k):
        for b in range(a + 1, k):
            pair_corrs.append(sleeve_returns[cols[a]].rolling(window).corr(sleeve_returns[cols[b]]))
    return sum(pair_corrs) / len(pair_corrs)


def _book_drawdown(sleeve_returns: pd.DataFrame) -> pd.Series:
    """Running drawdown of the equal-weight book equity from its trailing peak."""
    book = sleeve_returns.mean(axis=1).fillna(0.0)
    equity = (1.0 + book).cumprod()
    peak = equity.cummax()
    return equity / peak - 1.0


def regime_gate(sleeve_returns: pd.DataFrame, params: RegimeParams | None = None) -> pd.Series:
    """Hysteretic ``{0,1}`` crisis gate (1 = RISK_ON / TSMOM active, 0 = cash).

    State machine (single causal pass):
      * in RISK_ON, the OFF-trigger ``H < h_off AND ρ̄ > rho_off [AND dd < dd_off]``
        must hold ``persist`` consecutive bars to switch to RISK_OFF;
      * in RISK_OFF, the ON-trigger ``H > h_on OR ρ̄ < rho_on`` must hold
        ``persist`` consecutive bars to switch back.
    NaN feature values (warmup) make a trigger False, so the book defaults to
    RISK_ON until enough history exists — never spuriously into cash.

    Leak-free: the gate at bar t depends only on features computed from returns
    through t (trailing rolling windows). Consume via
    ``ensemble.Component(..., is_gate=True)``.
    """
    p = params or RegimeParams()
    H = book_trend_health(sleeve_returns, p.w_health, p.bars_per_year).to_numpy()
    rho = avg_pairwise_corr(sleeve_returns, p.w_corr).to_numpy()
    dd = _book_drawdown(sleeve_returns).to_numpy() if p.dd_off is not None else None

    n = len(sleeve_returns)
    gate = np.ones(n, dtype=float)
    state = 1  # start RISK_ON
    off_count = 0
    on_count = 0
    for t in range(n):
        h_t, r_t = H[t], rho[t]
        if state == 1:
            cond_off = (h_t < p.h_off) and (r_t > p.rho_off)
            if dd is not None:
                cond_off = cond_off and (dd[t] < p.dd_off)
            cond_off = bool(cond_off) and np.isfinite(h_t) and np.isfinite(r_t)
            off_count = off_count + 1 if cond_off else 0
            on_count = 0
            if off_count >= p.persist:
                state = 0
                off_count = 0
        else:
            cond_on = (h_t > p.h_on) or (r_t < p.rho_on)
            cond_on = bool(cond_on) and (np.isfinite(h_t) or np.isfinite(r_t))
            on_count = on_count + 1 if cond_on else 0
            off_count = 0
            if on_count >= p.persist:
                state = 1
                on_count = 0
        gate[t] = state
    return pd.Series(gate, index=sleeve_returns.index, name="regime_gate")


def regime_diagnostics(
    sleeve_returns: pd.DataFrame, params: RegimeParams | None = None
) -> pd.DataFrame:
    """Trend health, avg pairwise corr, and the resulting gate, aligned — for
    inspection / dashboards / face-validity checks against known crisis windows."""
    p = params or RegimeParams()
    return pd.DataFrame(
        {
            "trend_health": book_trend_health(sleeve_returns, p.w_health, p.bars_per_year),
            "avg_corr": avg_pairwise_corr(sleeve_returns, p.w_corr),
            "gate": regime_gate(sleeve_returns, p),
        },
        index=sleeve_returns.index,
    )
