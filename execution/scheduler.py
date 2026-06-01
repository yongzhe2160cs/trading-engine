"""
Execution integration (stage ⑤) — turn the book layer's target weights into
per-leg Almgren–Chriss child-order schedules. See
``docs/design_execution_integration.md``.

The book layer (#245) stops at *desired* weights; the live trader converts those
to target contracts using equity and price. This adapter takes the desired-vs-live
**delta** per symbol and produces, for each leg that clears the no-trade band, an
Almgren–Chriss trajectory (impact vs timing-risk optimal) plus a modelled cost.
Those schedules are then fed slice-by-slice to the existing maker-first / TWAP
executor in ``execution/broker.py``.

Single responsibility: schedule a delta. It is decoupled from *how* the target
was formed (TSMOM / ensemble / HRP / regime — all upstream) and from equity/price
(the caller works in contracts). Pure function of its inputs — no fetching, fully
deterministic and unit-testable.
"""

from __future__ import annotations

from dataclasses import dataclass

from execution.optimal import (
    ACParams,
    Schedule,
    cost_variance,
    expected_cost,
    optimal_trajectory,
)

__all__ = ["SchedulerConfig", "LegPlan", "plan_rebalance"]


@dataclass
class SchedulerConfig:
    """Execution-scheduling configuration.

    Attributes:
        n_intervals: number of child slices per rebalance.
        tau: interval length (in bars) for the AC schedule.
        no_trade_band: skip a leg whose |delta| is below this many contracts.
        no_trade_frac: ...or below this fraction of |current| contracts; the
            effective band is ``max(no_trade_band, no_trade_frac·|current|)``.
        urgency: 0 ≈ TWAP (cheap) … 1 ≈ immediate (fast). Routine rebalance ≈ 0.3;
            emergency de-risk ≈ 0.9.
        lam_min, lam_max: urgency→λ endpoints passed to ``ACParams.from_market``.
        eta_scale: temporary-impact scale passed through to ``from_market``.
    """

    n_intervals: int = 12
    tau: float = 1.0
    no_trade_band: float = 0.0
    no_trade_frac: float = 0.0
    urgency: float = 0.3
    lam_min: float = 1e-7
    lam_max: float = 1e-1
    eta_scale: float = 1.0


@dataclass
class LegPlan:
    """The execution plan for a single symbol's delta."""

    symbol: str
    delta: float
    schedule: Schedule
    est_cost: float
    est_variance: float
    urgency: float


def _band(current: float, config: SchedulerConfig) -> float:
    """Effective no-trade band for a leg = max(absolute band, frac·|current|)."""
    return max(config.no_trade_band, config.no_trade_frac * abs(current))


def plan_rebalance(
    current: dict[str, float],
    target: dict[str, float],
    market: dict[str, dict],
    config: SchedulerConfig | None = None,
) -> dict:
    """Plan a rebalance: per-symbol Almgren–Chriss schedules for the target-vs-
    current contract deltas.

    Args:
        current: symbol → current position in contracts.
        target: symbol → target position in contracts (from the book layer).
        market: symbol → {"sigma", "spread", "adv"} for the AC impact model
            (price vol per interval, full bid/ask spread, traded volume/interval).
        config: scheduling knobs (see :class:`SchedulerConfig`).

    Returns:
        {
          "legs": {symbol: LegPlan},        # legs that clear the no-trade band
          "skipped": [symbol, ...],         # zero or sub-band deltas
          "gross_turnover": float,          # Σ|delta| over planned legs
          "est_total_cost": float,          # Σ modelled cost over planned legs
        }

    A symbol present only in ``target`` opens from 0; only in ``current`` closes to
    0. Schedules are sign-preserving and each leg's trades sum to its delta.
    """
    config = config or SchedulerConfig()
    symbols = sorted(set(current) | set(target))

    legs: dict[str, LegPlan] = {}
    skipped: list[str] = []
    gross_turnover = 0.0
    est_total_cost = 0.0

    for sym in symbols:
        c = float(current.get(sym, 0.0))
        t = float(target.get(sym, 0.0))
        delta = t - c

        if abs(delta) <= _band(c, config):
            skipped.append(sym)
            continue

        m = market.get(sym, {})
        params = ACParams.from_market(
            sigma=float(m.get("sigma", 0.0)),
            spread=float(m.get("spread", 0.0)),
            adv=float(m.get("adv", 1.0)),
            urgency=config.urgency,
            eta_scale=config.eta_scale,
            lam_min=config.lam_min,
            lam_max=config.lam_max,
        )
        sched = optimal_trajectory(delta, config.n_intervals, config.tau, params)
        cost = expected_cost(sched, params, config.tau)
        var = cost_variance(sched, params, config.tau)

        legs[sym] = LegPlan(
            symbol=sym,
            delta=delta,
            schedule=sched,
            est_cost=cost,
            est_variance=var,
            urgency=config.urgency,
        )
        gross_turnover += abs(delta)
        est_total_cost += cost

    return {
        "legs": legs,
        "skipped": skipped,
        "gross_turnover": gross_turnover,
        "est_total_cost": est_total_cost,
    }
