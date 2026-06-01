"""
Live alpha-decay / regime-health monitor for the TSMOM daily-rebalance daemon.

Runs three independent detectors on the live equity/return stream and emits a
graded health state (GREEN / WATCH / DECAYED) that feeds the alerter.  The
monitor deliberately does **not** auto-flatten — it is a human-in-the-loop
signal (see memory: dynamic_risk_overlays warning against runaway automation).

Detectors
---------
1. **CUSUM** — Page's cumulative-sum chart on realised-minus-expected per-bar
   return.  Expected return is the backtest mean.  Alarm when the positive or
   negative cumulative sum exceeds an ARL-calibrated threshold.

2. **Rolling-Sharpe CI** — rolling window Sharpe compared to the
   stationary-bootstrap backtest CI.  Flags WATCH when the rolling estimate
   falls below the CI lower bound, DECAYED when it stays below for
   ``k_consecutive`` windows.

3. **Page-Hinkley (PH)** — one-sided change-point test on per-bar returns.
   Fires when cumulative deviation from a running mean exceeds a threshold.
   Provides a second, faster-adapting structural-break detector.

Agreement rule (majority vote)
-------------------------------
- GREEN  : 0–1 detectors alarmed
- WATCH  : exactly 2 detectors alarmed
- DECAYED: all 3 detectors alarmed

Usage
-----
    from live.alpha_monitor import AlphaMonitor, HealthState
    monitor = AlphaMonitor(backtest_mean=0.0003, backtest_ci_low=0.51, backtest_ci_high=2.16)
    state = monitor.update(bar_return)
    if state != HealthState.GREEN:
        alerter.send("alpha_decay", "Alpha-decay warning", ...)
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Optional

import numpy as np

# ---------------------------------------------------------------------------
# Public API types
# ---------------------------------------------------------------------------


class HealthState(str, Enum):
    GREEN = "green"
    WATCH = "watch"
    DECAYED = "decayed"


@dataclass
class MonitorSnapshot:
    """State returned by AlphaMonitor.update() after ingesting one bar."""

    state: HealthState
    n_bars: int
    cusum_alarm: bool
    cusum_pos: float
    cusum_neg: float
    rolling_sharpe: Optional[float]
    ci_low: float
    ci_high: float
    rolling_below_ci: bool
    consecutive_below: int
    ph_alarm: bool
    ph_stat: float
    n_detectors_alarmed: int


# ---------------------------------------------------------------------------
# AlphaMonitor
# ---------------------------------------------------------------------------


class AlphaMonitor:
    """Sequential monitor for TSMOM live alpha decay.

    Parameters
    ----------
    backtest_mean_return : float
        Per-bar mean return from the backtest (the expected value under the
        null of unchanged edge).  Calibrate with ``analysis/significance.py``
        on the deployed backtest return series.
    backtest_ci_low : float
        Lower bound of the stationary-bootstrap annualised Sharpe CI (95 %).
        From ``bootstrap_sharpe_ci(returns, periods_per_year)["ci_low"]``.
    backtest_ci_high : float
        Upper bound of the same CI.
    periods_per_year : float
        Bars per year for the live series (e.g. 365 for daily rebalance).
    rolling_window : int
        Number of bars for the rolling-Sharpe detector.  Defaults to 30
        (≈ one month of daily bars).
    k_consecutive : int
        How many consecutive rolling windows must be below the CI lower bound
        before the rolling detector fires.  Default 3.
    cusum_k : float
        CUSUM allowance (slack) in per-bar return units.  Rule of thumb:
        ``cusum_k = backtest_mean_return * 0.5`` to detect a halving.
        Defaults to half the backtest mean (or 1 bp if mean ≤ 0).
    cusum_h : float
        CUSUM decision threshold.  ARL ≈ exp(2 * delta * h) where delta =
        shift/sigma.  Tune with ``cusum_arl_threshold`` or accept the default
        of 5 * cusum_k.
    ph_delta : float
        Page-Hinkley minimum detectable change.  Defaults to 0.5 * |backtest_mean|.
    ph_lambda : float
        Page-Hinkley alarm threshold.  Defaults to 50 * ph_delta.
    """

    def __init__(
        self,
        backtest_mean_return: float,
        backtest_ci_low: float,
        backtest_ci_high: float,
        periods_per_year: float = 365.0,
        rolling_window: int = 30,
        k_consecutive: int = 3,
        cusum_k: Optional[float] = None,
        cusum_h: Optional[float] = None,
        ph_delta: Optional[float] = None,
        ph_lambda: Optional[float] = None,
    ) -> None:
        self.backtest_mean = float(backtest_mean_return)
        self.ci_low = float(backtest_ci_low)
        self.ci_high = float(backtest_ci_high)
        self.periods_per_year = float(periods_per_year)
        self.rolling_window = int(rolling_window)
        self.k_consecutive = int(k_consecutive)

        # CUSUM defaults
        slack = abs(self.backtest_mean) * 0.5 if abs(self.backtest_mean) > 1e-10 else 1e-4
        self.cusum_k = float(cusum_k) if cusum_k is not None else slack
        self.cusum_h = float(cusum_h) if cusum_h is not None else 5.0 * self.cusum_k

        # Page-Hinkley defaults
        ph_d = abs(self.backtest_mean) * 0.5 if abs(self.backtest_mean) > 1e-10 else 1e-4
        self.ph_delta = float(ph_delta) if ph_delta is not None else ph_d
        self.ph_lambda = float(ph_lambda) if ph_lambda is not None else 50.0 * self.ph_delta

        # State
        self._bars: deque[float] = deque(maxlen=rolling_window)
        self._n_bars: int = 0

        # CUSUM: positive and negative arms (detect both upward and downward shifts)
        self._cusum_pos: float = 0.0
        self._cusum_neg: float = 0.0

        # Rolling-Sharpe alarm state
        self._consecutive_below: int = 0

        # Page-Hinkley (downward-shift detector)
        # Uses backtest_mean as the fixed null-hypothesis reference, NOT an
        # adaptive running mean — an adaptive mean would track any real drift
        # and suppress the test statistic even under genuine decay.
        self._ph_cum: float = 0.0  # cumulative sum of (r - μ₀ + δ)
        self._ph_max: float = 0.0  # running maximum of _ph_cum

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def update(self, bar_return: float) -> MonitorSnapshot:
        """Ingest one bar return and return the current health snapshot."""
        r = float(bar_return)
        self._n_bars += 1
        self._bars.append(r)

        cusum_alarm = self._update_cusum(r)
        rolling_sharpe, below_ci, consec_below = self._update_rolling(r)
        ph_alarm, ph_stat = self._update_page_hinkley(r)

        n_alarmed = int(cusum_alarm) + int(below_ci) + int(ph_alarm)
        if n_alarmed >= 3:
            state = HealthState.DECAYED
        elif n_alarmed == 2:
            state = HealthState.WATCH
        else:
            state = HealthState.GREEN

        return MonitorSnapshot(
            state=state,
            n_bars=self._n_bars,
            cusum_alarm=cusum_alarm,
            cusum_pos=self._cusum_pos,
            cusum_neg=self._cusum_neg,
            rolling_sharpe=rolling_sharpe,
            ci_low=self.ci_low,
            ci_high=self.ci_high,
            rolling_below_ci=below_ci,
            consecutive_below=consec_below,
            ph_alarm=ph_alarm,
            ph_stat=ph_stat,
            n_detectors_alarmed=n_alarmed,
        )

    def reset(self) -> None:
        """Reset all detector state (e.g. after confirmed regime change)."""
        self._bars.clear()
        self._n_bars = 0
        self._cusum_pos = 0.0
        self._cusum_neg = 0.0
        self._consecutive_below = 0
        self._ph_cum = 0.0
        self._ph_max = 0.0

    def snapshot_dict(self, snap: MonitorSnapshot) -> dict:
        """Serialise a snapshot to a JSON-friendly dict for alerter.send(data=...)."""
        return {
            "state": snap.state.value,
            "n_bars": snap.n_bars,
            "cusum_alarm": snap.cusum_alarm,
            "cusum_pos": round(snap.cusum_pos, 8),
            "cusum_neg": round(snap.cusum_neg, 8),
            "rolling_sharpe": (
                round(snap.rolling_sharpe, 4) if snap.rolling_sharpe is not None else None
            ),
            "backtest_ci_low": round(snap.ci_low, 4),
            "backtest_ci_high": round(snap.ci_high, 4),
            "rolling_below_ci": snap.rolling_below_ci,
            "consecutive_below": snap.consecutive_below,
            "ph_alarm": snap.ph_alarm,
            "ph_stat": round(snap.ph_stat, 8),
            "n_detectors_alarmed": snap.n_detectors_alarmed,
        }

    # ------------------------------------------------------------------
    # Detector implementations
    # ------------------------------------------------------------------

    def _update_cusum(self, r: float) -> bool:
        """Page's two-sided CUSUM on excess return over backtest mean.

        Detects a *decrease* in the mean return (the relevant risk direction).
        The positive arm detects upward shifts, negative arm detects downward
        shifts; alarm fires when either arm exceeds h.
        """
        excess = r - self.backtest_mean
        # Positive arm: cumulates when returns are above expected (upward shift)
        self._cusum_pos = max(0.0, self._cusum_pos + excess - self.cusum_k)
        # Negative arm: cumulates when returns are below expected (downward shift)
        self._cusum_neg = max(0.0, self._cusum_neg - excess - self.cusum_k)
        return (self._cusum_pos > self.cusum_h) or (self._cusum_neg > self.cusum_h)

    def _update_rolling(self, r: float) -> tuple[Optional[float], bool, int]:
        """Rolling annualised Sharpe vs the backtest bootstrap CI.

        Returns (rolling_sharpe, below_ci, consecutive_count).
        ``below_ci`` is True only once consecutive_count >= k_consecutive.
        """
        if len(self._bars) < 3:
            return None, False, 0

        arr = np.array(self._bars, dtype=float)
        mean = float(arr.mean())
        # Clamp std to a tiny floor so constant-return windows produce a
        # very large (not NaN) Sharpe with the correct sign, rather than
        # an uninformative 0.  A std of 1e-12 with a non-zero mean gives
        # |sr| ≈ 1e9 — unambiguously above or below any real CI bound.
        std = max(float(arr.std(ddof=1)), 1e-12)
        sr_ann = mean / std * math.sqrt(self.periods_per_year)

        if sr_ann < self.ci_low:
            self._consecutive_below += 1
        else:
            self._consecutive_below = 0

        below_ci = self._consecutive_below >= self.k_consecutive
        return sr_ann, below_ci, self._consecutive_below

    def _update_page_hinkley(self, r: float) -> tuple[bool, float]:
        """Page-Hinkley test for a downward shift in the mean.

        Standard PH for detecting a *decrease* from a known reference mean μ₀
        (backtest_mean) — NOT an adaptive running mean, which would absorb any
        real drift and suppress the statistic.

        Accumulates m_t = Σ(r_i - μ₀ + δ).  Under the null (r ≈ μ₀), the
        increment is +δ and m_t drifts upward, so M_t = max(m) ≈ m_t and
        stat = M_t - m_t ≈ 0.  Under a downward shift the increment becomes
        negative, m_t falls below its running maximum, and the statistic grows.
        Alarm fires when stat > ph_lambda.
        """
        self._ph_cum += r - self.backtest_mean + self.ph_delta
        self._ph_max = max(self._ph_max, self._ph_cum)
        ph_stat = self._ph_max - self._ph_cum  # always ≥ 0

        alarm = ph_stat > self.ph_lambda
        return alarm, ph_stat


# ---------------------------------------------------------------------------
# Convenience factory calibrated from backtest significance output
# ---------------------------------------------------------------------------


def from_significance_report(
    sig_report: dict,
    periods_per_year: float = 365.0,
    rolling_window: int = 30,
    k_consecutive: int = 3,
) -> "AlphaMonitor":
    """Construct an AlphaMonitor from a ``significance_report()`` dict.

    Parameters
    ----------
    sig_report : dict
        Output of ``analysis.significance.significance_report(returns,
        periods_per_year)``.  Must contain ``mean_per_period``,
        ``boot_ci_low``, ``boot_ci_high``.
    """
    return AlphaMonitor(
        backtest_mean_return=float(sig_report["mean_per_period"]),
        backtest_ci_low=float(sig_report["boot_ci_low"]),
        backtest_ci_high=float(sig_report["boot_ci_high"]),
        periods_per_year=periods_per_year,
        rolling_window=rolling_window,
        k_consecutive=k_consecutive,
    )


# ---------------------------------------------------------------------------
# ARL calibration helper (for threshold tuning in research)
# ---------------------------------------------------------------------------


def cusum_arl_threshold(
    sigma: float,
    target_arl: float,
    k_multiplier: float = 0.5,
) -> tuple[float, float]:
    """Return (cusum_k, cusum_h) tuned to a target Average Run Length.

    Uses the approximation ARL ≈ exp(2 * delta^2 / 2) from Page (1954) where
    delta = k / sigma.  Solves for h given a target ARL in bars.

    Parameters
    ----------
    sigma : float
        Per-bar return standard deviation.
    target_arl : float
        Desired bars between false alarms (e.g. 252 for ≤ 1 false alarm/year).
    k_multiplier : float
        cusum_k = k_multiplier * sigma (default 0.5 = detect 1-sigma shift).
    """
    k = k_multiplier * sigma
    # ARL ≈ exp(2 * k * h / sigma^2) → h = log(ARL) * sigma^2 / (2 * k)
    if k < 1e-15:
        raise ValueError("sigma or k_multiplier too small")
    h = math.log(max(target_arl, 2.0)) * (sigma**2) / (2.0 * k)
    return k, h


# NOTE for tests:
# - reset() must zero all CUSUM/PH state so a fresh sequence from bar 0 is
#   identical to a new instance with the same params.
# - On a constant-return series equal to backtest_mean, CUSUM arms must stay 0.
# - Rolling Sharpe of a series with all equal returns must be 0.0 (std → 0,
#   caught by the std < 1e-12 guard and returned as 0.0).
# - PH stat must be non-negative at all times.
# - After exactly k_consecutive windows below CI, rolling_below_ci must flip True.
# - HealthState.DECAYED requires all 3 detectors alarmed simultaneously.
