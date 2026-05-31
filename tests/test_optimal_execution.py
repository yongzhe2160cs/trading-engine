"""Tests for Almgren–Chriss optimal execution (``execution/optimal.py``).

Invariants from ``docs/design_execution.md``:
  * trades sum to total; holdings monotone from total → 0 (conservation);
  * risk_aversion=0 ⇒ schedule == TWAP (regression to the risk-neutral case);
  * more risk-aversion / more vol ⇒ more front-loaded;
  * more temporary impact ⇒ flatter (closer to TWAP);
  * cost and variance are non-negative and move the expected way;
  * urgency→λ map is monotone and hits its endpoints.
"""

from __future__ import annotations

import numpy as np
import pytest

from execution.optimal import (
    ACParams,
    cost_variance,
    expected_cost,
    kappa,
    optimal_trajectory,
    twap_schedule,
    urgency_to_lambda,
)


def test_twap_conservation_and_monotone():
    s = twap_schedule(total=1000.0, n_intervals=10, tau=1.0)
    assert s.trades.sum() == pytest.approx(1000.0)
    assert s.holdings[0] == pytest.approx(1000.0)
    assert s.holdings[-1] == pytest.approx(0.0)
    assert np.all(np.diff(s.holdings) <= 1e-9)  # non-increasing
    assert np.allclose(s.trades, 100.0)  # even slices


def test_risk_neutral_reduces_to_twap():
    p = ACParams(sigma=0.02, eta=1e-4, gamma=1e-5, risk_aversion=0.0)
    s = optimal_trajectory(1000.0, 10, 1.0, p)
    twap = twap_schedule(1000.0, 10, 1.0)
    assert np.allclose(s.holdings, twap.holdings, atol=1e-9)
    assert s.half_life == float("inf")


def test_conservation_general():
    p = ACParams(sigma=0.05, eta=1e-4, gamma=1e-5, risk_aversion=1e-3)
    s = optimal_trajectory(500.0, 20, 1.0, p)
    assert s.trades.sum() == pytest.approx(500.0)
    assert s.holdings[0] == pytest.approx(500.0)
    assert s.holdings[-1] == pytest.approx(0.0)
    assert np.all(np.diff(s.holdings) <= 1e-9)


def test_more_risk_aversion_more_frontloaded():
    base = ACParams(sigma=0.05, eta=1e-4, gamma=1e-5, risk_aversion=1e-4)
    urgent = ACParams(sigma=0.05, eta=1e-4, gamma=1e-5, risk_aversion=1e-2)
    s_base = optimal_trajectory(1000.0, 20, 1.0, base)
    s_urgent = optimal_trajectory(1000.0, 20, 1.0, urgent)
    assert s_urgent.trades[0] > s_base.trades[0]
    assert s_urgent.half_life < s_base.half_life


def test_more_vol_more_frontloaded():
    calm = ACParams(sigma=0.02, eta=1e-4, gamma=1e-5, risk_aversion=1e-3)
    wild = ACParams(sigma=0.10, eta=1e-4, gamma=1e-5, risk_aversion=1e-3)
    s_calm = optimal_trajectory(1000.0, 20, 1.0, calm)
    s_wild = optimal_trajectory(1000.0, 20, 1.0, wild)
    assert s_wild.trades[0] > s_calm.trades[0]


def test_more_impact_flatter():
    cheap = ACParams(sigma=0.05, eta=1e-5, gamma=1e-6, risk_aversion=1e-3)
    pricey = ACParams(sigma=0.05, eta=1e-2, gamma=1e-3, risk_aversion=1e-3)
    s_cheap = optimal_trajectory(1000.0, 20, 1.0, cheap)
    s_pricey = optimal_trajectory(1000.0, 20, 1.0, pricey)
    # higher temporary impact → flatter → first slice closer to the TWAP 50/interval
    assert s_pricey.trades[0] < s_cheap.trades[0]


def test_buy_side_sign_preserved():
    p = ACParams(sigma=0.05, eta=1e-4, gamma=1e-5, risk_aversion=1e-3)
    s = optimal_trajectory(-1000.0, 10, 1.0, p)  # a buy / cover
    assert s.trades.sum() == pytest.approx(-1000.0)
    assert s.holdings[0] == pytest.approx(-1000.0)
    assert s.holdings[-1] == pytest.approx(0.0)


def test_costs_nonnegative_and_variance_drops_with_urgency():
    calm = ACParams(sigma=0.05, eta=1e-4, gamma=1e-5, epsilon=1e-3, risk_aversion=1e-5)
    urgent = ACParams(sigma=0.05, eta=1e-4, gamma=1e-5, epsilon=1e-3, risk_aversion=1e-1)
    s_calm = optimal_trajectory(1000.0, 20, 1.0, calm)
    s_urgent = optimal_trajectory(1000.0, 20, 1.0, urgent)
    assert expected_cost(s_calm, calm, 1.0) >= 0
    assert cost_variance(s_calm, calm, 1.0) >= 0
    # front-loading reduces timing-risk variance (the urgent schedule holds less)
    assert cost_variance(s_urgent, urgent, 1.0) < cost_variance(s_calm, calm, 1.0)


def test_urgency_to_lambda_monotone_endpoints():
    assert urgency_to_lambda(0.0) == pytest.approx(1e-7)
    assert urgency_to_lambda(1.0) == pytest.approx(1e-1)
    grid = [urgency_to_lambda(u) for u in np.linspace(0, 1, 11)]
    assert all(b > a for a, b in zip(grid, grid[1:]))


def test_kappa_zero_when_risk_neutral():
    p = ACParams(sigma=0.05, eta=1e-4, risk_aversion=0.0)
    assert kappa(p, 1.0) == 0.0


def test_from_market_constructor():
    p = ACParams.from_market(sigma=0.03, spread=0.5, adv=1e6, urgency=0.5)
    assert p.sigma == 0.03
    assert p.epsilon == pytest.approx(0.25)
    assert p.eta > 0 and p.gamma > 0
    assert p.risk_aversion == pytest.approx(urgency_to_lambda(0.5))
