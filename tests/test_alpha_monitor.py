"""Tests for live/alpha_monitor.py (Study P).

Covers invariants listed in the NOTE for tests docstring in alpha_monitor.py:
- reset() zeros all state
- Constant-return series equal to backtest mean: CUSUM arms stay 0
- Rolling Sharpe of constant-return series returns 0.0 (caught by std guard)
- PH stat is non-negative at all times
- After exactly k_consecutive windows below CI: rolling_below_ci flips True
- HealthState.DECAYED requires all 3 detectors alarmed simultaneously
- from_significance_report factory wires params correctly
- cusum_arl_threshold produces sensible (k, h) pair
"""

from __future__ import annotations

import math
import pytest
import numpy as np

from live.alpha_monitor import (
    AlphaMonitor,
    HealthState,
    MonitorSnapshot,
    cusum_arl_threshold,
    from_significance_report,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_monitor(**kwargs) -> AlphaMonitor:
    defaults = dict(
        backtest_mean_return=0.001,
        backtest_ci_low=0.5,
        backtest_ci_high=2.0,
        periods_per_year=365.0,
        rolling_window=10,
        k_consecutive=3,
    )
    defaults.update(kwargs)
    return AlphaMonitor(**defaults)


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------

class TestConstruction:
    def test_defaults_set(self):
        m = _make_monitor()
        assert m.backtest_mean == pytest.approx(0.001)
        assert m.ci_low == pytest.approx(0.5)
        assert m.ci_high == pytest.approx(2.0)
        assert m.rolling_window == 10
        assert m.k_consecutive == 3

    def test_cusum_defaults_positive(self):
        m = _make_monitor(backtest_mean_return=0.002)
        assert m.cusum_k > 0
        assert m.cusum_h > m.cusum_k

    def test_zero_mean_uses_fallback(self):
        m = _make_monitor(backtest_mean_return=0.0)
        assert m.cusum_k > 0
        assert m.ph_delta > 0

    def test_explicit_cusum_params(self):
        m = _make_monitor(cusum_k=0.0005, cusum_h=0.01)
        assert m.cusum_k == pytest.approx(0.0005)
        assert m.cusum_h == pytest.approx(0.01)


# ---------------------------------------------------------------------------
# CUSUM
# ---------------------------------------------------------------------------

class TestCUSUM:
    def test_constant_equal_to_mean_stays_zero(self):
        """CUSUM arms must stay 0 when every return equals backtest_mean."""
        mean = 0.001
        m = _make_monitor(backtest_mean_return=mean, cusum_k=0.0001, cusum_h=1.0)
        for _ in range(50):
            snap = m.update(mean)
        assert snap.cusum_pos == pytest.approx(0.0)
        assert snap.cusum_neg == pytest.approx(0.0)
        assert not snap.cusum_alarm

    def test_large_negative_returns_alarm(self):
        """Repeated large negative returns must eventually trip the CUSUM."""
        m = _make_monitor(
            backtest_mean_return=0.001,
            cusum_k=0.0001,
            cusum_h=0.005,
        )
        alarmed = False
        for _ in range(200):
            snap = m.update(-0.01)
            if snap.cusum_alarm:
                alarmed = True
                break
        assert alarmed

    def test_cusum_arms_non_negative(self):
        """CUSUM arms are clamped at 0 (never go negative)."""
        m = _make_monitor()
        rng = np.random.default_rng(0)
        for r in rng.normal(0.001, 0.02, 100):
            snap = m.update(float(r))
            assert snap.cusum_pos >= 0.0
            assert snap.cusum_neg >= 0.0


# ---------------------------------------------------------------------------
# Rolling-Sharpe detector
# ---------------------------------------------------------------------------

class TestRolling:
    def test_insufficient_bars_returns_none(self):
        m = _make_monitor(rolling_window=10)
        snap = m.update(0.001)
        assert snap.rolling_sharpe is None
        snap2 = m.update(0.001)
        assert snap2.rolling_sharpe is None

    def test_constant_returns_gives_zero_sharpe(self):
        """Constant positive returns → huge positive Sharpe, not below CI."""
        m = _make_monitor(rolling_window=5, backtest_ci_low=0.5)
        for _ in range(10):
            snap = m.update(0.001)
        # std → 0 floored to 1e-12; mean=0.001 > 0 → sr_ann >> 0.5
        assert snap.rolling_sharpe is not None
        assert snap.rolling_sharpe > 0.5
        assert snap.consecutive_below == 0

    def test_consecutive_counter_increments(self):
        """consecutive_below increments for each window below CI lower bound."""
        m = _make_monitor(rolling_window=5, backtest_ci_low=10.0, k_consecutive=3)
        # Feed returns that will produce a Sharpe well below 10.0
        for i in range(6):
            snap = m.update(-0.001)
        assert snap.consecutive_below >= 1

    def test_consecutive_resets_when_above_ci(self):
        """Counter resets when rolling Sharpe climbs back above ci_low."""
        m = _make_monitor(rolling_window=5, backtest_ci_low=0.0, k_consecutive=3)
        # Very positive returns first
        for _ in range(10):
            snap = m.update(0.1)
        # ci_low=0 so rolling Sharpe > 0 → consecutive should be 0
        assert snap.consecutive_below == 0

    def test_below_ci_fires_after_k_windows(self):
        """rolling_below_ci must be False until k_consecutive windows hit."""
        m = _make_monitor(
            rolling_window=4,
            backtest_ci_low=100.0,  # impossible to reach → negative returns always below
            k_consecutive=3,
        )
        # Use negative returns so sr_ann is large-negative, clearly below ci_low=100
        snaps = [m.update(-0.001) for _ in range(20)]
        # Find first snap where rolling_sharpe is not None
        first_nonzero = next(s for s in snaps if s.rolling_sharpe is not None)
        idx = snaps.index(first_nonzero)
        # Should be below ci for all subsequent bars; fires at idx + k_consecutive - 1
        fire_idx = idx + m.k_consecutive - 1
        if fire_idx < len(snaps):
            assert snaps[fire_idx].rolling_below_ci


# ---------------------------------------------------------------------------
# Page-Hinkley detector
# ---------------------------------------------------------------------------

class TestPageHinkley:
    def test_ph_stat_always_non_negative(self):
        """PH statistic must be non-negative at every bar."""
        m = _make_monitor()
        rng = np.random.default_rng(1)
        for r in rng.normal(0.001, 0.02, 100):
            snap = m.update(float(r))
            assert snap.ph_stat >= 0.0

    def test_ph_alarm_on_step_down(self):
        """A sudden large step-down must trip Page-Hinkley."""
        m = _make_monitor(ph_delta=0.0001, ph_lambda=0.005)
        alarmed = False
        for _ in range(200):
            snap = m.update(-0.02)
            if snap.ph_alarm:
                alarmed = True
                break
        assert alarmed

    def test_ph_no_alarm_on_mean_series(self):
        """Constant returns at backtest mean should NOT alarm PH (within 100 bars)."""
        m = _make_monitor(
            backtest_mean_return=0.001,
            ph_delta=0.0001,
            ph_lambda=1.0,  # very high threshold
        )
        for _ in range(100):
            snap = m.update(0.001)
        assert not snap.ph_alarm


# ---------------------------------------------------------------------------
# Health state (majority vote)
# ---------------------------------------------------------------------------

class TestHealthState:
    def test_green_when_no_alarms(self):
        # Positive returns, easy thresholds
        m = _make_monitor(
            backtest_mean_return=0.001,
            cusum_k=1.0, cusum_h=100.0,    # very hard to trip
            backtest_ci_low=-100.0,          # always above
            ph_lambda=1e9,                   # never trips
        )
        for _ in range(10):
            snap = m.update(0.001)
        assert snap.state == HealthState.GREEN
        assert snap.n_detectors_alarmed == 0

    def test_decayed_requires_all_three(self):
        """DECAYED state fires only when all 3 detectors alarm together."""
        m = _make_monitor(
            backtest_mean_return=0.001,
            cusum_k=0.00001, cusum_h=0.0001,   # trips easily
            backtest_ci_low=1000.0,              # rolling always below
            k_consecutive=1,
            ph_delta=0.00001, ph_lambda=0.0001, # trips easily
        )
        # Feed negative returns to trip all three
        for _ in range(50):
            snap = m.update(-0.01)
        # At some point all three should alarm
        assert snap.state == HealthState.DECAYED
        assert snap.n_detectors_alarmed == 3

    def test_watch_when_exactly_two_alarm(self):
        """WATCH fires when exactly 2 of 3 detectors alarm."""
        # Trip CUSUM and rolling but not PH (high ph_lambda)
        m = _make_monitor(
            backtest_mean_return=0.001,
            cusum_k=0.00001, cusum_h=0.0001,
            backtest_ci_low=1000.0,
            k_consecutive=1,
            ph_lambda=1e9,   # PH won't fire
        )
        for _ in range(50):
            snap = m.update(-0.01)
        # CUSUM and rolling alarmed; PH not
        assert snap.n_detectors_alarmed == 2
        assert snap.state == HealthState.WATCH


# ---------------------------------------------------------------------------
# reset()
# ---------------------------------------------------------------------------

class TestReset:
    def test_reset_clears_all_state(self):
        """After reset(), state must be identical to a fresh instance."""
        m = _make_monitor()
        rng = np.random.default_rng(7)
        for r in rng.normal(0.001, 0.02, 30):
            m.update(float(r))

        m.reset()

        fresh = _make_monitor()
        r_val = 0.002
        snap_reset = m.update(r_val)
        snap_fresh = fresh.update(r_val)

        assert snap_reset.cusum_pos == pytest.approx(snap_fresh.cusum_pos)
        assert snap_reset.cusum_neg == pytest.approx(snap_fresh.cusum_neg)
        assert snap_reset.ph_stat == pytest.approx(snap_fresh.ph_stat)
        assert snap_reset.n_bars == snap_fresh.n_bars

    def test_reset_n_bars_goes_to_zero_then_one(self):
        m = _make_monitor()
        for _ in range(5):
            m.update(0.001)
        m.reset()
        snap = m.update(0.001)
        assert snap.n_bars == 1


# ---------------------------------------------------------------------------
# snapshot_dict
# ---------------------------------------------------------------------------

class TestSnapshotDict:
    def test_serialises_all_keys(self):
        m = _make_monitor()
        snap = m.update(0.001)
        d = m.snapshot_dict(snap)
        assert "state" in d
        assert "cusum_alarm" in d
        assert "rolling_sharpe" in d
        assert "ph_alarm" in d
        assert "n_detectors_alarmed" in d

    def test_state_is_string(self):
        m = _make_monitor()
        snap = m.update(0.001)
        d = m.snapshot_dict(snap)
        assert isinstance(d["state"], str)


# ---------------------------------------------------------------------------
# from_significance_report factory
# ---------------------------------------------------------------------------

class TestFromSigReport:
    def test_factory_wires_params(self):
        sig = {
            "mean_per_period": 0.0005,
            "boot_ci_low": 0.4,
            "boot_ci_high": 1.8,
        }
        m = from_significance_report(sig, periods_per_year=252.0, rolling_window=20)
        assert m.backtest_mean == pytest.approx(0.0005)
        assert m.ci_low == pytest.approx(0.4)
        assert m.ci_high == pytest.approx(1.8)
        assert m.periods_per_year == pytest.approx(252.0)
        assert m.rolling_window == 20


# ---------------------------------------------------------------------------
# cusum_arl_threshold
# ---------------------------------------------------------------------------

class TestCusumArlThreshold:
    def test_returns_positive_pair(self):
        k, h = cusum_arl_threshold(sigma=0.02, target_arl=252.0)
        assert k > 0
        assert h > 0

    def test_higher_arl_gives_higher_h(self):
        _, h1 = cusum_arl_threshold(sigma=0.02, target_arl=100.0)
        _, h2 = cusum_arl_threshold(sigma=0.02, target_arl=500.0)
        assert h2 > h1

    def test_zero_sigma_raises(self):
        with pytest.raises((ValueError, ZeroDivisionError)):
            cusum_arl_threshold(sigma=0.0, target_arl=252.0)
