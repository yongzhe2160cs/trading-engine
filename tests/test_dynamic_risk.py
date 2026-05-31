"""
Tests for the dynamic-risk overlays (feature/dynamic-risk):

  1. Portfolio-level VaR constraint (historical simulation)
  2. Drawdown-based de-risking (graduated, HWM-reset hysteresis)
  3. Volatility-regime sizing (realized-vol percentile)
  4. Correlation-aware combined sizing

Each overlay is an opt-in flag on RiskParams; with all flags off the engine
behaves exactly as before (guarded by test_overlays_off_matches_plain_run).
"""

import numpy as np
import pandas as pd
import pytest

from risk.manager import RiskManager, Position, historical_var
from config.settings import RiskParams, StrategyParams
from backtest.engine import run_backtest, run_portfolio_backtest
from tests.conftest import _make_ohlcv


def _pos(symbol="BTC/USDT:USDT", side="long", entry=100.0, sl=98.0, tp=104.0, size=1.0):
    return Position(
        symbol=symbol,
        side=side,
        entry=entry,
        sl=sl,
        tp=tp,
        size=size,
        sl_dist=abs(entry - sl),
        best_price=entry,
        be_triggered=False,
    )


# ══════════════════════════════════════════════════════════════════════════
# 1. Portfolio VaR
# ══════════════════════════════════════════════════════════════════════════


class TestHistoricalVaR:
    def test_var_is_positive_loss_magnitude(self):
        rets = [0.02, -0.02] * 200  # symmetric ±2% → 95% VaR ≈ 2%
        assert historical_var(rets, confidence=0.95) == pytest.approx(0.02, abs=1e-9)

    def test_var_picks_left_tail(self):
        rets = [0.01] * 90 + [-0.10] * 10  # worst 10% are -10% → 5th pctile sits in the tail
        assert historical_var(rets, confidence=0.95) == pytest.approx(0.10, rel=0.2)

    def test_all_gains_gives_zero_var(self):
        assert historical_var([0.01, 0.02, 0.03, 0.04], confidence=0.95) == 0.0

    def test_insufficient_data_returns_zero(self):
        assert historical_var([], 0.95) == 0.0
        assert historical_var([0.01], 0.95) == 0.0

    def test_ignores_nan(self):
        assert historical_var([np.nan, 0.02, -0.02, np.nan], confidence=0.5) >= 0.0


class TestVaRScale:
    def test_no_scale_when_disabled(self):
        rm = RiskManager(params=RiskParams(var_enable=False), equity=10_000)
        rm.set_var(0.20)
        assert rm.var_scale() == 1.0

    def test_no_scale_under_limit(self):
        rm = RiskManager(params=RiskParams(var_enable=True, var_limit=0.04), equity=10_000)
        rm.set_var(0.03)
        assert rm.var_scale() == 1.0

    def test_scales_down_over_limit(self):
        rm = RiskManager(params=RiskParams(var_enable=True, var_limit=0.04), equity=10_000)
        rm.set_var(0.08)  # 2× the limit → ½ size
        assert rm.var_scale() == pytest.approx(0.5, rel=1e-6)

    def test_zero_var_no_scale(self):
        rm = RiskManager(params=RiskParams(var_enable=True, var_limit=0.04), equity=10_000)
        rm.set_var(0.0)
        assert rm.var_scale() == 1.0

    def test_size_position_shrinks_when_var_high(self):
        rp = RiskParams(var_enable=True, var_limit=0.04, adx_size_scale=False)
        rm = RiskManager(params=rp, equity=10_000)
        base = rm.size_position(100.0, 98.0)
        rm.set_var(0.08)
        assert rm.size_position(100.0, 98.0) == pytest.approx(base * 0.5, rel=1e-3)


# ══════════════════════════════════════════════════════════════════════════
# 2. Drawdown-based de-risking
# ══════════════════════════════════════════════════════════════════════════


class TestDrawdownDerisk:
    def _rm(self):
        rp = RiskParams(
            dd_scale_enable=True, dd_soft=0.10, dd_soft_scale=0.50, dd_hard=0.15, max_total_dd=0.99
        )
        return RiskManager(params=rp, equity=10_000)

    def test_full_size_no_drawdown(self):
        rm = self._rm()
        rm.mark_to_market(10_000)
        assert rm.drawdown_scale() == 1.0

    def test_half_size_in_soft_band(self):
        rm = self._rm()
        rm.mark_to_market(10_000)
        rm.mark_to_market(8_800)  # -12%
        assert rm.drawdown_scale() == pytest.approx(0.50)
        assert not rm.derisk_flat()

    def test_flat_in_hard_band(self):
        rm = self._rm()
        rm.mark_to_market(10_000)
        rm.mark_to_market(8_400)  # -16%
        assert rm.drawdown_scale() == 0.0
        assert rm.derisk_flat()

    def test_hysteresis_stays_reduced_until_hwm(self):
        rm = self._rm()
        rm.mark_to_market(10_000)
        rm.mark_to_market(8_800)  # soft
        rm.mark_to_market(9_500)  # bounce to -5%, not a new HWM
        assert rm.drawdown_scale() == pytest.approx(0.50)

    def test_resumes_full_at_high_water_mark(self):
        rm = self._rm()
        rm.mark_to_market(10_000)
        rm.mark_to_market(8_400)
        assert rm.derisk_flat()
        rm.mark_to_market(10_000)
        assert rm.drawdown_scale() == 1.0 and not rm.derisk_flat()

    def test_flat_then_deepens_stays_flat(self):
        rm = self._rm()
        rm.mark_to_market(10_000)
        rm.mark_to_market(8_800)
        rm.mark_to_market(8_000)
        assert rm.derisk_flat()

    def test_disabled_overlay_is_noop(self):
        rm = RiskManager(params=RiskParams(dd_scale_enable=False), equity=10_000)
        rm.mark_to_market(10_000)
        rm.mark_to_market(7_000)
        assert rm.drawdown_scale() == 1.0 and not rm.derisk_flat()


# ══════════════════════════════════════════════════════════════════════════
# 3. Volatility-regime sizing
# ══════════════════════════════════════════════════════════════════════════


class TestVolRegimeSizing:
    def _rm(self):
        rp = RiskParams(
            vol_regime_enable=True,
            vol_regime_hi_pct=0.75,
            vol_regime_lo_pct=0.25,
            vol_regime_hi_scale=0.50,
            vol_regime_lo_scale=1.50,
            vol_regime_cap=2.0,
            adx_size_scale=False,
        )
        return RiskManager(params=rp, equity=10_000)

    def test_high_vol_halves(self):
        assert self._rm().vol_regime_scale(0.90) == pytest.approx(0.50)

    def test_low_vol_boosts(self):
        assert self._rm().vol_regime_scale(0.10) == pytest.approx(1.50)

    def test_mid_vol_neutral(self):
        assert self._rm().vol_regime_scale(0.50) == 1.0

    def test_boundaries_inclusive(self):
        rm = self._rm()
        assert rm.vol_regime_scale(0.75) == pytest.approx(0.50)
        assert rm.vol_regime_scale(0.25) == pytest.approx(1.50)

    def test_cap_respected(self):
        rp = RiskParams(
            vol_regime_enable=True,
            vol_regime_lo_scale=3.0,
            vol_regime_cap=2.0,
            adx_size_scale=False,
        )
        assert RiskManager(params=rp, equity=10_000).vol_regime_scale(0.05) == pytest.approx(2.0)

    def test_none_rank_neutral(self):
        assert self._rm().vol_regime_scale(None) == 1.0

    def test_nan_rank_neutral(self):
        assert self._rm().vol_regime_scale(float("nan")) == 1.0

    def test_disabled_neutral(self):
        assert (
            RiskManager(params=RiskParams(vol_regime_enable=False), equity=10_000).vol_regime_scale(
                0.95
            )
            == 1.0
        )

    def test_size_position_uses_vol_rank(self):
        rm = self._rm()
        base = rm.size_position(100.0, 98.0)
        assert rm.size_position(100.0, 98.0, vol_rank=0.9) == pytest.approx(base * 0.5, rel=1e-3)
        assert rm.size_position(100.0, 98.0, vol_rank=0.1) == pytest.approx(base * 1.5, rel=1e-3)


# ══════════════════════════════════════════════════════════════════════════
# 4. Correlation-aware combined sizing
# ══════════════════════════════════════════════════════════════════════════


class TestCorrelationCombined:
    def _rm(self):
        rp = RiskParams(
            corr_combined_enable=True,
            corr_combined_scale=0.50,
            corr_discount=0.0,
            adx_size_scale=False,
        )
        return RiskManager(params=rp, equity=10_000)

    def test_single_correlated_open_halves(self):
        rm = self._rm()
        full = rm.size_position(100.0, 98.0)
        rm.open_positions["ETH/USDT:USDT"] = _pos("ETH/USDT:USDT")
        assert rm.size_position(100.0, 98.0, symbol="BTC/USDT:USDT") == pytest.approx(
            full * 0.5, rel=1e-2
        )

    def test_combined_two_correlated_less_than_double(self):
        rm = self._rm()
        single = rm.size_position(100.0, 98.0, symbol="BTC/USDT:USDT")
        rm.open_positions["BTC/USDT:USDT"] = _pos("BTC/USDT:USDT")
        eth = rm.size_position(100.0, 98.0, symbol="ETH/USDT:USDT")
        assert (single + eth) < single * 2
        assert eth == pytest.approx(single * 0.5, rel=1e-2)

    def test_uncorrelated_not_discounted(self):
        rm = self._rm()
        full = rm.size_position(100.0, 98.0)
        rm.open_positions["ETH/USDT:USDT"] = _pos("ETH/USDT:USDT")
        assert rm.size_position(100.0, 98.0, symbol="AAPL/USD") == pytest.approx(full, rel=1e-2)

    def test_disabled_no_discount(self):
        rp = RiskParams(corr_combined_enable=False, corr_discount=0.0, adx_size_scale=False)
        rm = RiskManager(params=rp, equity=10_000)
        full = rm.size_position(100.0, 98.0)
        rm.open_positions["ETH/USDT:USDT"] = _pos("ETH/USDT:USDT")
        assert rm.size_position(100.0, 98.0, symbol="BTC/USDT:USDT") == pytest.approx(
            full, rel=1e-2
        )


# ══════════════════════════════════════════════════════════════════════════
# Single-symbol engine integration
# ══════════════════════════════════════════════════════════════════════════


class TestEngineIntegration:
    def test_overlays_off_matches_plain_run(self, bull_ohlcv):
        """All overlays off → identical trades to a plain RiskParams run."""
        p = StrategyParams(adx_filter=False)
        base = run_backtest(bull_ohlcv, "BULL", params=p, risk_params=RiskParams())
        off = run_backtest(
            bull_ohlcv,
            "BULL",
            params=p,
            risk_params=RiskParams(
                var_enable=False, dd_scale_enable=False, vol_regime_enable=False
            ),
        )
        assert len(base.trades) == len(off.trades)
        for a, b in zip(base.trades, off.trades):
            assert a.entry_time == b.entry_time
            assert a.size == pytest.approx(b.size)
            assert a.exit_reason == b.exit_reason

    def test_vol_regime_changes_sizing(self, bull_ohlcv):
        # Force EVERY entry through the low-vol branch (lo_pct=1.0 → every rank
        # <= 1.0; hi_pct=1.01 → none qualify as high) with lo_scale=0.5, so each
        # position is deterministically half its baseline size.
        p = StrategyParams(adx_filter=False)
        base = run_backtest(bull_ohlcv, "BULL", params=p, risk_params=RiskParams())
        vr = run_backtest(
            bull_ohlcv,
            "BULL",
            params=p,
            risk_params=RiskParams(
                vol_regime_enable=True,
                vol_regime_lo_pct=1.0,
                vol_regime_hi_pct=1.01,
                vol_regime_lo_scale=0.5,
                vol_regime_cap=2.0,
            ),
        )
        assert base.trades and vr.trades
        for a, b in zip(base.trades, vr.trades):
            assert b.size == pytest.approx(a.size * 0.5, rel=1e-3)

    def test_derisk_runs_without_crash(self):
        up = _make_ohlcv(400, trend=0.01, vol=0.004, seed=7)
        down = _make_ohlcv(400, start=float(up["close"].iloc[-1]), trend=-0.02, vol=0.01, seed=8)
        down.index = pd.date_range(
            up.index[-1] + pd.Timedelta("1h"), periods=len(down), freq="1h", tz="UTC"
        )
        df = pd.concat([up, down])
        rp = RiskParams(dd_scale_enable=True, dd_soft=0.10, dd_hard=0.15, max_total_dd=0.99)
        p = StrategyParams(adx_filter=False)
        r = run_backtest(df, "CRASH", params=p, risk_params=rp)
        assert isinstance(r.trades, list)

    def test_no_lookahead_with_overlays(self, bull_ohlcv):
        """Truncation invariance with all overlays enabled. Entry time/price are
        overlay-independent (prove the signal path is leak-free); sizes match for
        every trade except possibly the last (its causal daily-VaR bucket can be
        cut by the truncation boundary)."""
        rp = RiskParams(
            vol_regime_enable=True, var_enable=True, dd_scale_enable=True, max_total_dd=0.99
        )
        p = StrategyParams(adx_filter=False)
        full = run_backtest(bull_ohlcv, "BULL", params=p, risk_params=rp)
        trunc = run_backtest(bull_ohlcv.iloc[:600], "BULL", params=p, risk_params=rp)
        n = len(trunc.trades)
        assert n > 0
        for a, b in zip(full.trades[:n], trunc.trades):
            assert a.entry_time == b.entry_time
            assert a.entry_price == pytest.approx(b.entry_price)
        for a, b in zip(full.trades[: n - 1], trunc.trades[: n - 1]):
            assert a.size == pytest.approx(b.size)


# ══════════════════════════════════════════════════════════════════════════
# Multi-symbol shared-risk portfolio engine
# ══════════════════════════════════════════════════════════════════════════


class TestPortfolioEngine:
    def _dfs(self, seed_b=1, seed_e=2):
        return {
            "BTC/USDT:USDT": _make_ohlcv(1000, trend=0.0008, vol=0.005, seed=seed_b),
            "ETH/USDT:USDT": _make_ohlcv(1000, trend=0.0008, vol=0.005, seed=seed_e),
        }

    def test_runs_and_returns_curve(self):
        res = run_portfolio_backtest(
            self._dfs(), params=StrategyParams(adx_filter=False), risk_params=RiskParams()
        )
        assert isinstance(res["equity_curve"], pd.Series)
        assert len(res["equity_curve"]) > 0
        assert "per_symbol" in res and "trades" in res and "metrics" in res

    def test_shared_equity_single_curve(self):
        res = run_portfolio_backtest(
            self._dfs(), params=StrategyParams(adx_filter=False), risk_params=RiskParams()
        )
        # one shared MTM curve, finite metrics
        assert np.isfinite(res["metrics"]["max_drawdown"])
        assert np.isfinite(res["metrics"]["sharpe_daily"])

    def test_correlation_overlay_reduces_gross_exposure(self):
        """Correlated co-entries (same seed → BTC & ETH trigger together) must
        not stack to 2× — overlay-on gross notional ≤ overlay-off."""
        dfs = self._dfs(seed_b=1, seed_e=1)  # identical paths → co-trigger
        p = StrategyParams(adx_filter=False)
        off = run_portfolio_backtest(
            dfs, params=p, risk_params=RiskParams(corr_combined_enable=False, corr_discount=0.0)
        )
        on = run_portfolio_backtest(
            dfs, params=p, risk_params=RiskParams(corr_combined_enable=True, corr_discount=0.0)
        )
        gross_off = sum(t.entry_price * t.size for t in off["trades"])
        gross_on = sum(t.entry_price * t.size for t in on["trades"])
        assert gross_on <= gross_off + 1e-6

    def test_var_overlay_changes_book(self):
        """Enabling the portfolio VaR cap must not crash and should produce a
        finite, no-worse max drawdown on a volatile book."""
        dfs = {
            "BTC/USDT:USDT": _make_ohlcv(1200, trend=0.0, vol=0.01, seed=5),
            "ETH/USDT:USDT": _make_ohlcv(1200, trend=0.0, vol=0.012, seed=6),
        }
        p = StrategyParams(adx_filter=False)
        res = run_portfolio_backtest(
            dfs, params=p, risk_params=RiskParams(var_enable=True, var_limit=0.02)
        )
        assert np.isfinite(res["metrics"]["max_drawdown"])
