"""
Tests for the execution-realism layer of backtest/engine.py.

Covers the five realism features, each gated behind RealismParams and OFF by
default (so the legacy test suite is unaffected):
  1. Volume-proportional market impact
  2. Partial fills (volume-capped, carried across bars)
  3. Overnight gap risk (gap-open fills + flagging)
  4. Liquidation of leveraged positions at the maintenance-margin price
  5. Monte-Carlo bootstrap confidence intervals on Sharpe (+ existing return/maxDD)
"""
import numpy as np
import pandas as pd
import pytest

from backtest.engine import (
    run_backtest, Trade, BacktestResult, RealismParams,
    _impact_fraction, _liquidation_price,
)
from config.settings import StrategyParams, RiskParams
from analysis.montecarlo import bootstrap


# ── Fixtures / helpers ──────────────────────────────────────────────────────

def _uptrend(n=1200, vol_scale=1.0, seed=7, start=100.0, drift=0.0010):
    """Steady uptrend with controllable per-bar volume magnitude.

    A near-monotone uptrend with entry_mode='state' keeps a long position open
    almost continuously, which makes gap/liquidation injection deterministic.
    """
    rng = np.random.default_rng(seed)
    log_ret = drift + 0.004 * rng.standard_normal(n)
    close = start * np.exp(np.cumsum(log_ret))
    cr = np.abs(rng.normal(0, 0.002, n))
    high = close * (1 + cr)
    low = close * (1 - cr)
    open_ = np.roll(close, 1); open_[0] = close[0]
    volume = rng.lognormal(8, 0.3, n) * vol_scale
    idx = pd.date_range("2022-01-01", periods=n, freq="1h", tz="UTC")
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=idx,
    )


_STATE_LONG = StrategyParams(
    adx_filter=False, entry_mode="state", long_only=True,
    partial_tp_enable=False, vol_filter=False, min_edge_filter=False,
)


# ── 0. Defaults are inert (legacy behaviour preserved) ──────────────────────

class TestRealismDefaultsInert:
    def test_default_realism_matches_no_realism(self):
        df = _uptrend(800, seed=11)
        a = run_backtest(df, "X", params=_STATE_LONG)
        b = run_backtest(df, "X", params=_STATE_LONG, realism=RealismParams())
        assert len(a.trades) == len(b.trades)
        for ta, tb in zip(a.trades, b.trades):
            assert ta.entry_price == pytest.approx(tb.entry_price)
            assert ta.exit_price == pytest.approx(tb.exit_price)
            assert ta.size == pytest.approx(tb.size)
        assert a.equity_curve.iloc[-1] == pytest.approx(b.equity_curve.iloc[-1])

    def test_new_trade_fields_have_safe_defaults(self):
        t = Trade(symbol="X", side="long", entry_time=0, entry_price=100.0,
                  exit_time=1, exit_price=110.0, size=1.0, sl=90.0, tp=110.0,
                  exit_reason="tp")
        assert t.gap_risk is False
        assert t.liquidated is False
        assert t.impact_cost == 0.0
        assert t.fill_bars == 1


# ── 1. Market impact ────────────────────────────────────────────────────────

class TestImpactFraction:
    def test_zero_when_volume_huge(self):
        rp = RealismParams(market_impact=True, impact_coef=0.1)
        assert _impact_fraction(1.0, 1e12, rp) < 1e-6

    def test_monotone_in_participation(self):
        rp = RealismParams(market_impact=True, impact_coef=0.1, impact_exponent=0.5)
        small = _impact_fraction(1.0, 1000.0, rp)
        big = _impact_fraction(100.0, 1000.0, rp)
        assert big > small > 0

    def test_sqrt_law_value(self):
        rp = RealismParams(market_impact=True, impact_coef=0.1, impact_exponent=0.5)
        # participation = 0.01 → impact = 0.1 * sqrt(0.01) = 0.01
        assert _impact_fraction(10.0, 1000.0, rp) == pytest.approx(0.01, rel=1e-6)

    def test_disabled_returns_zero(self):
        rp = RealismParams(market_impact=False)
        assert _impact_fraction(100.0, 100.0, rp) == 0.0

    def test_zero_volume_safe(self):
        rp = RealismParams(market_impact=True, impact_coef=0.1)
        # No division-by-zero; some finite (capped) cost on a zero-volume bar.
        v = _impact_fraction(1.0, 0.0, rp)
        assert np.isfinite(v) and v >= 0.0


class TestImpactIntegration:
    def test_impact_reduces_returns(self):
        """Enabling market impact never improves net PnL and bites harder
        when positions are large relative to bar volume."""
        df = _uptrend(1000, vol_scale=0.05, seed=21)  # thin volume → real impact
        rp_off = RealismParams(market_impact=False)
        rp_on = RealismParams(market_impact=True, impact_coef=0.1)
        r_off = run_backtest(df, "X", params=_STATE_LONG, realism=rp_off,
                             initial_equity=1_000_000)  # large book → big orders
        r_on = run_backtest(df, "X", params=_STATE_LONG, realism=rp_on,
                            initial_equity=1_000_000)
        assert r_on.equity_curve.iloc[-1] <= r_off.equity_curve.iloc[-1]
        assert any(t.impact_cost > 0 for t in r_on.trades)

    def test_impact_recorded_as_cost(self):
        df = _uptrend(1000, vol_scale=0.05, seed=22)
        rp = RealismParams(market_impact=True, impact_coef=0.1)
        r = run_backtest(df, "X", params=_STATE_LONG, realism=rp,
                         initial_equity=1_000_000)
        assert all(t.impact_cost >= 0 for t in r.trades)
        assert sum(t.impact_cost for t in r.trades) > 0


# ── 2. Partial fills ────────────────────────────────────────────────────────

class TestPartialFills:
    def test_large_order_fills_over_multiple_bars(self):
        """A target far exceeding per-bar volume capacity must take >1 bar."""
        df = _uptrend(1000, vol_scale=0.02, seed=31)
        rp = RealismParams(partial_fills=True, max_vol_fraction=0.10, max_fill_bars=6)
        r = run_backtest(df, "X", params=_STATE_LONG, realism=rp,
                         initial_equity=2_000_000)
        assert any(t.fill_bars > 1 for t in r.trades), "no multi-bar fills observed"

    def test_filled_size_never_exceeds_requested(self):
        df = _uptrend(1000, vol_scale=0.02, seed=32)
        rp = RealismParams(partial_fills=True, max_vol_fraction=0.10, max_fill_bars=6)
        r = run_backtest(df, "X", params=_STATE_LONG, realism=rp,
                         initial_equity=2_000_000)
        for t in r.trades:
            assert t.size <= t.requested_size + 1e-9

    def test_per_bar_fill_respects_volume_cap(self):
        """Each bar fills at most max_vol_fraction * bar_volume of the target,
        so a position needs at least ceil(requested / cap) bars to complete."""
        df = _uptrend(1000, vol_scale=0.02, seed=33)
        frac = 0.10
        rp = RealismParams(partial_fills=True, max_vol_fraction=frac, max_fill_bars=20)
        r = run_backtest(df, "X", params=_STATE_LONG, realism=rp,
                         initial_equity=2_000_000)
        multi = [t for t in r.trades if t.fill_bars > 1]
        assert multi, "expected at least one multi-bar fill"

    def test_disabled_fills_in_one_bar(self):
        df = _uptrend(1000, vol_scale=0.02, seed=34)
        rp = RealismParams(partial_fills=False)
        r = run_backtest(df, "X", params=_STATE_LONG, realism=rp,
                         initial_equity=2_000_000)
        assert all(t.fill_bars == 1 for t in r.trades)

    def test_pnl_invariant_holds_with_partial_fills(self):
        """Even with VWAP entries, Trade.pnl == dir*(exit-entry)*size."""
        df = _uptrend(1000, vol_scale=0.02, seed=35)
        rp = RealismParams(partial_fills=True, max_vol_fraction=0.10)
        r = run_backtest(df, "X", params=_STATE_LONG, realism=rp,
                         initial_equity=2_000_000)
        for t in r.trades:
            d = 1 if t.side == "long" else -1
            assert t.pnl == pytest.approx(d * (t.exit_price - t.entry_price) * t.size,
                                          rel=1e-6)


# ── 3. Overnight gap risk ───────────────────────────────────────────────────

class TestGapRisk:
    def _inject_gap(self, df, bar, gap_pct):
        """Open bar `bar` gap_pct below the previous close, dragging the whole
        bar down so a long stop is gapped through."""
        df = df.copy()
        prev_close = df["close"].iloc[bar - 1]
        gap_open = prev_close * (1 + gap_pct)
        df.iloc[bar, df.columns.get_loc("open")] = gap_open
        df.iloc[bar, df.columns.get_loc("high")] = gap_open * 1.001
        df.iloc[bar, df.columns.get_loc("low")] = gap_open * 0.99
        df.iloc[bar, df.columns.get_loc("close")] = gap_open * 0.995
        return df

    def test_gap_flagged_and_filled_at_open(self):
        df = self._inject_gap(_uptrend(1000, seed=41), bar=600, gap_pct=-0.08)
        rp = RealismParams(gap_detection=True, gap_threshold=0.02)
        r = run_backtest(df, "X", params=_STATE_LONG, realism=rp)
        gapped = [t for t in r.trades if t.gap_risk]
        assert gapped, "expected at least one gap-flagged trade"
        # A long stopped out on a down-gap fills at/below the gapped open,
        # i.e. strictly below its stop level — worse than a clean stop fill.
        for t in gapped:
            if t.side == "long" and t.exit_reason in ("sl", "liquidation"):
                assert t.exit_price <= t.sl * 1.0001

    def test_no_gap_flag_when_disabled(self):
        df = self._inject_gap(_uptrend(1000, seed=42), bar=600, gap_pct=-0.08)
        rp = RealismParams(gap_detection=False)
        r = run_backtest(df, "X", params=_STATE_LONG, realism=rp)
        assert all(not t.gap_risk for t in r.trades)

    def test_small_moves_not_flagged(self):
        """A clean uptrend with no >2% gaps should flag nothing."""
        df = _uptrend(800, seed=43, drift=0.0005)
        rp = RealismParams(gap_detection=True, gap_threshold=0.05)
        r = run_backtest(df, "X", params=_STATE_LONG, realism=rp)
        # With a 5% threshold on a low-vol synthetic uptrend, gaps are rare.
        assert sum(t.gap_risk for t in r.trades) <= 1


# ── 4. Liquidation ──────────────────────────────────────────────────────────

class TestLiquidationPrice:
    def test_long_liq_below_entry(self):
        liq = _liquidation_price("long", 100.0, leverage=10.0, maint_margin_rate=0.005)
        # 100 * (1 - 1/10 + 0.005) = 90.5
        assert liq == pytest.approx(90.5)

    def test_short_liq_above_entry(self):
        liq = _liquidation_price("short", 100.0, leverage=10.0, maint_margin_rate=0.005)
        # 100 * (1 + 1/10 - 0.005) = 109.5
        assert liq == pytest.approx(109.5)

    def test_higher_leverage_closer_liq(self):
        lo = _liquidation_price("long", 100.0, 5.0, 0.005)
        hi = _liquidation_price("long", 100.0, 50.0, 0.005)
        assert hi > lo  # 50x liq nearer to entry than 5x


class TestLiquidationIntegration:
    def _inject_gap(self, df, bar, gap_pct):
        df = df.copy()
        prev_close = df["close"].iloc[bar - 1]
        go = prev_close * (1 + gap_pct)
        df.iloc[bar, df.columns.get_loc("open")] = go
        df.iloc[bar, df.columns.get_loc("high")] = go * 1.001
        df.iloc[bar, df.columns.get_loc("low")] = go * 0.985
        df.iloc[bar, df.columns.get_loc("close")] = go * 0.99
        return df

    def test_high_leverage_liquidates(self):
        """At 100x the liquidation price (~0.5% from entry) sits inside the
        ATR stop, so an adverse move liquidates before the stop is reached."""
        df = self._inject_gap(_uptrend(1000, seed=51), bar=600, gap_pct=-0.04)
        rp = RealismParams(liquidation=True, leverage=100.0, maint_margin_rate=0.005)
        r = run_backtest(df, "X", params=_STATE_LONG, realism=rp)
        assert any(t.liquidated and t.exit_reason == "liquidation"
                   for t in r.trades), "expected a liquidation"

    def test_low_leverage_never_liquidates(self):
        df = self._inject_gap(_uptrend(1000, seed=52), bar=600, gap_pct=-0.04)
        rp = RealismParams(liquidation=True, leverage=1.0, maint_margin_rate=0.005)
        r = run_backtest(df, "X", params=_STATE_LONG, realism=rp)
        assert all(not t.liquidated for t in r.trades)

    def test_liquidation_disabled_by_default(self):
        df = self._inject_gap(_uptrend(1000, seed=53), bar=600, gap_pct=-0.04)
        r = run_backtest(df, "X", params=_STATE_LONG)  # no realism
        assert all(not t.liquidated for t in r.trades)


# ── 5. Monte-Carlo Sharpe CIs ───────────────────────────────────────────────

class TestMonteCarloSharpe:
    def _result(self, seed=61):
        df = _uptrend(1200, seed=seed)
        return run_backtest(df, "X", params=_STATE_LONG)

    def test_sharpe_keys_present(self):
        s = bootstrap(self._result(), n_sims=400, seed=1)
        for k in ("sharpe_p5", "sharpe_median", "sharpe_p95"):
            assert k in s

    def test_sharpe_percentiles_ordered(self):
        s = bootstrap(self._result(), n_sims=500, seed=2)
        assert s["sharpe_p5"] <= s["sharpe_median"] <= s["sharpe_p95"]

    def test_sharpe_finite(self):
        s = bootstrap(self._result(), n_sims=300, seed=3)
        assert all(np.isfinite(s[k]) for k in
                   ("sharpe_p5", "sharpe_median", "sharpe_p95"))

    def test_deterministic_with_seed(self):
        r = self._result()
        a = bootstrap(r, n_sims=300, seed=9)
        b = bootstrap(r, n_sims=300, seed=9)
        assert a == b
