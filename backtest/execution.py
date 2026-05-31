"""
Order-execution cost modelling.

The rest of the engine (``backtest/engine.py``, ``strategy/tsmom.py``) prices
fills with flat per-fill fees + slippage. This module is the dedicated home for
the *execution-quality* questions those flat numbers gloss over:

  * **Passive vs aggressive entry** — what does it cost (in expectation) to post a
    resting limit order at mid that fills only some of the time, vs just crossing
    the spread as a taker?  (:class:`CostModel.expected_limit_bps`,
    :func:`CostModel.breakeven_fill_prob`)
  * **Market impact & order splitting** — when an order is large relative to the
    bar's volume, how much impact does it pay, and how much of that is recovered
    by splitting it into a TWAP of child clips?  (:func:`CostModel.impact_bps`,
    :func:`twap_cost_bps`)
  * **Fee tiers** — Bybit's VIP ladder lowers taker fees and pays maker rebates as
    30-day volume grows; what tier does an account of a given size reach and what
    is the per-trade fee delta?  (:data:`BYBIT_FEE_TIERS`, :func:`bybit_fee_tier`)

Everything here is a pure function of its inputs (no I/O, no global state) so it
is cheap to unit-test and safe to call from both the vectorised and event-driven
backtests. All costs are in **basis points** (1 bp = 0.01%) and use the
signed-cost convention: *positive = cost to the trader* (a maker rebate is a
negative cost).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


# ---------------------------------------------------------------------------
# Bybit fee tiers (USDT perpetuals)
# ---------------------------------------------------------------------------
# Maker / taker fees in bps as a function of trailing-30-day USD volume. Bybit's
# derivatives VIP ladder is keyed off 30d volume (and an asset-balance criterion
# we ignore here). Negative maker = rebate. The exact numbers move over time and
# with promotions; what matters for the model is the *shape* — larger accounts
# pay less taker and eventually earn a maker rebate.
#   (min_30d_volume_usd, taker_bps, maker_bps, label)
BYBIT_FEE_TIERS = [
    (0,             5.50,  2.00, "Non-VIP"),
    (10_000_000,    4.50,  1.50, "VIP 1"),
    (50_000_000,    4.00,  1.00, "VIP 2"),
    (100_000_000,   3.50,  0.50, "VIP 3"),
    (250_000_000,   3.20,  0.00, "VIP 4"),
    (500_000_000,   3.00, -0.50, "VIP 5"),
    (1_000_000_000, 2.50, -1.50, "Supreme"),
]


def bybit_fee_tier(volume_30d_usd: float) -> dict:
    """Return the fee tier reached at a given trailing-30-day USD volume.

    Returns a dict ``{tier, label, min_30d_volume_usd, taker_bps, maker_bps}``.
    """
    tier_idx = 0
    chosen = BYBIT_FEE_TIERS[0]
    for i, row in enumerate(BYBIT_FEE_TIERS):
        if volume_30d_usd >= row[0]:
            tier_idx, chosen = i, row
        else:
            break
    min_vol, taker, maker, label = chosen
    return {
        "tier": tier_idx,
        "label": label,
        "min_30d_volume_usd": min_vol,
        "taker_bps": taker,
        "maker_bps": maker,
    }


# ---------------------------------------------------------------------------
# Cost model
# ---------------------------------------------------------------------------
@dataclass
class CostModel:
    """Fee + slippage + impact assumptions, all in basis points.

    The defaults mirror ``config.settings`` (Bybit non-VIP): taker 5.5 bps, maker
    2.0 bps, 5 bps slippage. ``impact_coef`` is the linear market-impact
    coefficient — impact (bps) = ``impact_coef * participation_rate * 1e4`` where
    participation = order_notional / bar_volume_notional. Default 0 keeps the old
    (impact-free) behaviour; set it to model large orders.
    """

    taker_bps: float = 5.5
    maker_bps: float = 2.0
    slippage_bps: float = 5.0
    impact_coef: float = 0.0
    # Probability a resting limit at mid fills within the decision window.
    maker_fill_prob: float = 0.70
    # Adverse-selection penalty (bps) paid when a limit MISSES and we chase with a
    # taker at the end of the window. The fills you *win* passively are
    # disproportionately the ones where price came to you (i.e. moved against your
    # desired direction); the ones you *miss* are where price ran away and you must
    # now pay up to catch it. This term captures that asymmetry — without it,
    # passive execution looks free, which it never is.
    adverse_fill_bps: float = 1.0

    # ---- aggressive (taker) execution ------------------------------------
    def taker_cost_bps(self) -> float:
        """Signed cost (bps) of crossing the spread as a taker: fee + slippage."""
        return self.taker_bps + self.slippage_bps

    # ---- market impact ---------------------------------------------------
    def impact_bps(self, notional: float, bar_volume_notional: float) -> float:
        """Linear market-impact term (bps) for a single clip.

        Impact scales with participation rate; because cost = impact_bps × notional
        and impact_bps itself scales with notional, the *dollar* cost of a clip is
        quadratic in its size — which is exactly why splitting helps
        (see :func:`twap_cost_bps`).
        """
        if not self.impact_coef or bar_volume_notional <= 0:
            return 0.0
        return self.impact_coef * (notional / bar_volume_notional) * 1e4

    # ---- passive (limit / post-only) execution ---------------------------
    def expected_limit_bps(self, *, notional: float = 0.0,
                           bar_volume_notional: float = 0.0,
                           fill_prob: Optional[float] = None) -> float:
        """Expected signed cost (bps) of posting a passive limit at mid.

        With probability ``p`` the order rests and fills as a maker (paying the
        maker fee / earning the rebate, no spread crossed). With probability
        ``1 - p`` it misses and we cross with a taker, paying taker fee + slippage
        + the adverse-fill penalty. Market impact (if modelled) applies once the
        size actually trades, on either path.
        """
        p = self.maker_fill_prob if fill_prob is None else fill_prob
        p = min(max(p, 0.0), 1.0)
        impact = self.impact_bps(notional, bar_volume_notional)
        maker_leg = self.maker_bps + impact
        taker_leg = self.taker_bps + self.slippage_bps + self.adverse_fill_bps + impact
        return p * maker_leg + (1.0 - p) * taker_leg

    def breakeven_fill_prob(self) -> float:
        """Fill probability at which passive entry ties aggressive entry on cost.

        Solves ``p·maker + (1-p)·(taker+slip+adverse) == taker+slip`` for ``p``.
        Below this fill rate, posting passively costs *more* in expectation than
        just crossing the spread (the misses are too expensive). Impact cancels
        (it applies to both styles) so it drops out.
        """
        market = self.taker_bps + self.slippage_bps
        taker_leg = self.taker_bps + self.slippage_bps + self.adverse_fill_bps
        maker_leg = self.maker_bps
        denom = taker_leg - maker_leg
        if denom == 0:
            return 0.0
        return float(min(max((taker_leg - market) / denom, 0.0), 1.0))


# ---------------------------------------------------------------------------
# TWAP / order-splitting cost model
# ---------------------------------------------------------------------------
def twap_cost_bps(notional: float, bar_volume_notional: float, *,
                  n_children: int, cost_model: CostModel,
                  per_bar_drift_bps: float = 0.0) -> dict:
    """Decompose the cost of executing ``notional`` as a TWAP of ``n_children``.

    Splitting a parent order into ``N`` equal clips over ``N`` consecutive bars
    trades market impact for execution (timing) risk:

    * **Impact** — under linear impact the *cost* of a clip is quadratic in its
      size, so N equal clips each pay ~1/N the per-unit impact of the one-shot
      order: the average per-notional impact falls from ``impact_bps(Q)`` to
      ``impact_bps(Q/N)``.
    * **Timing risk** — spreading the fill over N bars leaves the unfilled
      remainder exposed to price drift. Expected timing cost is modelled as the
      per-bar drift times the average number of bars a unit waits, ≈ (N-1)/2.

    Returns the impact/timing breakdown (all bps of the parent notional).
    """
    n = max(int(n_children), 1)
    oneshot_impact = cost_model.impact_bps(notional, bar_volume_notional)
    child_impact = cost_model.impact_bps(notional / n, bar_volume_notional)
    timing_bps = per_bar_drift_bps * (n - 1) / 2.0
    return {
        "n_children": n,
        "oneshot_impact_bps": oneshot_impact,
        "twap_impact_bps": child_impact,
        "impact_saving_bps": oneshot_impact - child_impact,
        "timing_risk_bps": timing_bps,
        "net_saving_bps": (oneshot_impact - child_impact) - timing_bps,
    }
