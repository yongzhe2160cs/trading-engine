"""
Optimal execution scheduling — Almgren & Chriss (2000).

See ``docs/design_execution.md`` for the full derivation. This is the
*scheduling* layer that sits ABOVE the per-slice executors already in
``execution/broker.py`` (maker-first PostOnly, TWAP). Given a target position
change of ``total`` contracts, it decides **how big each child slice is and
when** — trading off market-impact cost against the timing risk of carrying an
unexecuted position while the price moves.

TWAP (slice evenly) is the risk-neutral special case. Almgren–Chriss generalises
it: front-load when urgent (high vol / high risk-aversion), stretch out when
impact dominates. The single operator-facing dial is ``urgency ∈ [0,1]`` (mapped
to the risk-aversion λ), so the daemon passes *why* it is trading — a routine
rebalance vs. an emergency de-risk — and gets the right schedule.

Pure numpy; no scipy. All quantities are in *price-per-contract* units; calibrate
σ, ε from live quotes (``ACParams.from_market``) and η, γ from the executions
table once it exists (next_improvements Item 3).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "ACParams",
    "Schedule",
    "kappa",
    "optimal_trajectory",
    "twap_schedule",
    "expected_cost",
    "cost_variance",
    "urgency_to_lambda",
]


@dataclass
class Schedule:
    """An execution schedule.

    Attributes:
        holdings: holdings remaining after each interval, length N+1, from
            ``total`` down to 0 (``holdings[0] == total``, ``holdings[-1] == 0``).
        trades: shares executed in each interval, length N; ``sum == total``.
        times: interval end times t_k = k·τ, length N+1.
        half_life: 1/κ — the timescale over which the order mostly completes
            (``inf`` for the TWAP / risk-neutral schedule).
    """

    holdings: np.ndarray
    trades: np.ndarray
    times: np.ndarray
    half_life: float


@dataclass
class ACParams:
    """Almgren–Chriss model parameters (price-per-contract units).

    Attributes:
        sigma: price volatility per interval.
        eta: temporary-impact coefficient (price per unit trade *rate*).
        gamma: permanent-impact coefficient (price per unit trade rate).
        epsilon: fixed / half-spread cost per unit traded.
        risk_aversion: λ ≥ 0. 0 → minimise expected cost (TWAP); large → minimise
            variance (trade immediately).
    """

    sigma: float
    eta: float
    gamma: float = 0.0
    epsilon: float = 0.0
    risk_aversion: float = 0.0

    @classmethod
    def from_market(
        cls,
        sigma: float,
        spread: float,
        adv: float,
        urgency: float = 0.3,
        eta_scale: float = 1.0,
        lam_min: float = 1e-7,
        lam_max: float = 1e-1,
    ) -> "ACParams":
        """Wire σ and ε from live market data; set η so a full-ADV trade costs
        roughly one interval's vol, γ a tenth of η (a conservative literature
        prior), and λ from ``urgency``.

        ``spread`` is the full bid/ask spread (ε = spread/2). ``adv`` is the
        average traded volume per interval, used only to scale η to sane units.
        This is the *un-calibrated* fallback — once the executions table has
        realised slippage-vs-rate data, fit η, γ from it instead.
        """
        eta = eta_scale * sigma / max(adv, 1e-9)
        return cls(
            sigma=sigma,
            eta=eta,
            gamma=eta / 10.0,
            epsilon=spread / 2.0,
            risk_aversion=urgency_to_lambda(urgency, lam_min, lam_max),
        )


def urgency_to_lambda(urgency: float, lam_min: float = 1e-7, lam_max: float = 1e-1) -> float:
    """Monotone log-spaced map ``[0,1] → [lam_min, lam_max]``.

    urgency=0 → lam_min (≈ TWAP), urgency=1 → lam_max (≈ immediate). Log spacing
    because risk-aversion acts multiplicatively on the schedule's decay rate.
    """
    u = float(np.clip(urgency, 0.0, 1.0))
    return float(lam_min * (lam_max / lam_min) ** u)


def kappa(p: ACParams, tau: float) -> float:
    """Schedule decay rate κ (per unit time).

        η̃  = η·(1 − γτ/(2η)),   κ̃² = λσ²/η̃,   κ = arccosh(κ̃²τ²/2 + 1) / τ

    Returns 0.0 in the risk-neutral limit (λ=0 → linear/TWAP trajectory). Guards
    the degenerate η̃ ≤ 0 case (permanent impact swamping temporary) by flooring
    η̃ at a small positive value.
    """
    if p.risk_aversion <= 0.0 or p.eta <= 0.0:
        return 0.0
    eta_tilde = p.eta * (1.0 - p.gamma * tau / (2.0 * p.eta))
    eta_tilde = max(eta_tilde, 1e-12)
    kappa_tilde_sq = p.risk_aversion * p.sigma**2 / eta_tilde
    arg = kappa_tilde_sq * tau**2 / 2.0 + 1.0
    return float(np.arccosh(arg) / tau)


def twap_schedule(total: float, n_intervals: int, tau: float = 1.0) -> Schedule:
    """Even (TWAP) liquidation — the risk-neutral λ→0 reference schedule."""
    n = int(n_intervals)
    holdings = total * (1.0 - np.arange(n + 1) / n)
    holdings[-1] = 0.0
    trades = -np.diff(holdings)
    times = np.arange(n + 1) * tau
    return Schedule(holdings=holdings, trades=trades, times=times, half_life=float("inf"))


def optimal_trajectory(total: float, n_intervals: int, tau: float, p: ACParams) -> Schedule:
    """Almgren–Chriss optimal schedule for executing ``total`` over ``n_intervals``
    of length ``tau``.

        x_k = total · sinh(κ(T − t_k)) / sinh(κT),   T = n_intervals·τ

    Reduces **exactly** to :func:`twap_schedule` when ``risk_aversion == 0``. The
    trade list always sums to ``total`` (conservation) and holdings are monotone
    from ``total`` to 0. ``total`` may be negative (a buy / cover); the schedule
    is sign-preserving.
    """
    n = int(n_intervals)
    k = kappa(p, tau)
    if k <= 0.0:
        return twap_schedule(total, n, tau)

    T = n * tau
    t = np.arange(n + 1) * tau
    holdings = total * np.sinh(k * (T - t)) / np.sinh(k * T)
    holdings[0] = total
    holdings[-1] = 0.0
    trades = -np.diff(holdings)
    return Schedule(holdings=holdings, trades=trades, times=t, half_life=1.0 / k)


def expected_cost(schedule: Schedule, p: ACParams, tau: float) -> float:
    """Expected implementation-shortfall cost of a schedule.

    Permanent impact on the still-held book plus temporary impact and the fixed
    half-spread on each slice:
        E = Σ_k [ γ·n_k·x_k  +  ε·|n_k|  +  η·n_k²/τ ]
    where n_k is the slice and x_k the post-slice holdings. Non-negative for a
    well-formed schedule.
    """
    n_k = schedule.trades
    x_k = schedule.holdings[1:]
    perm = p.gamma * np.sum(n_k * x_k)
    fixed = p.epsilon * np.sum(np.abs(n_k))
    temp = p.eta * np.sum(n_k**2) / tau
    return float(perm + fixed + temp)


def cost_variance(schedule: Schedule, p: ACParams, tau: float) -> float:
    """Variance of the implementation shortfall: σ²·Σ_k τ·x_k² over the holdings
    carried through each interval. Lower for a front-loaded (urgent) schedule."""
    x_k = schedule.holdings[1:]
    return float(p.sigma**2 * tau * np.sum(x_k**2))
