"""
Tests for config/validate.py — parameter sanity checks that catch
misconfiguration before a position is opened.
"""
import pytest
from config.settings import StrategyParams, RiskParams
from config.validate import validate_config, validate_execution_config, ConfigError


class TestValidateConfig:
    def test_valid_defaults_produce_no_errors(self):
        issues = validate_config(StrategyParams(), RiskParams())
        errors = [i for i in issues if i.startswith("ERROR")]
        assert errors == [], f"Default config raised errors: {errors}"

    # ── EMA consistency ────────────────────────────────────────────────
    def test_ema_fast_ge_slow_is_error(self):
        p = StrategyParams(ema_fast=50, ema_slow=20)
        issues = validate_config(p, RiskParams())
        assert any("ema_fast" in i and "ERROR" in i for i in issues)

    def test_ema_fast_equal_slow_is_error(self):
        p = StrategyParams(ema_fast=20, ema_slow=20)
        issues = validate_config(p, RiskParams())
        assert any("ema_fast" in i and "ERROR" in i for i in issues)

    @pytest.mark.parametrize(
        "overrides",
        [
            {"ema_fast": 1.5},
            {"rsi_period": 0},
            {"rsi_ob": float("nan")},
            {"rsi_os": -1},
            {"rsi_ob_trending": 101},
            {"vol_filter_pct": 1.0},
            {"max_hold_bars": -1},
            {"entry_mode": "sometimes"},
            {"long_only": True, "short_only": True},
        ],
    )
    def test_rejects_invalid_foundational_strategy_values(self, overrides):
        issues = validate_config(StrategyParams(**overrides), RiskParams())
        assert any(issue.startswith("ERROR") for issue in issues)

    # ── Minimum net-edge filter ────────────────────────────────────────
    def test_min_edge_cost_mult_zero_is_error(self):
        p = StrategyParams(min_edge_filter=True, min_edge_cost_mult=0.0)
        issues = validate_config(p, RiskParams())
        assert any("min_edge_cost_mult" in i and "ERROR" in i for i in issues)

    def test_min_edge_high_mult_is_warning(self):
        p = StrategyParams(min_edge_filter=True, min_edge_cost_mult=30.0)
        issues = validate_config(p, RiskParams())
        assert any("min_edge_cost_mult" in i and "WARNING" in i for i in issues)

    def test_negative_cost_estimate_is_error(self):
        p = StrategyParams(min_edge_filter=True, est_round_trip_cost_bps=-1.0)
        issues = validate_config(p, RiskParams())
        assert any("est_round_trip_cost_bps" in i and "ERROR" in i for i in issues)

    # ── RSI bounds ─────────────────────────────────────────────────────
    def test_rsi_os_ge_rsi_ob_is_error(self):
        p = StrategyParams(rsi_os=70, rsi_ob=35)
        issues = validate_config(p, RiskParams())
        assert any("rsi" in i.lower() and "ERROR" in i for i in issues)

    def test_rsi_ob_trending_le_rsi_ob_is_warning(self):
        p = StrategyParams(rsi_ob=65, rsi_ob_trending=60)   # backwards
        issues = validate_config(p, RiskParams())
        assert any("rsi_ob_trending" in i for i in issues)

    # ── ATR multipliers ────────────────────────────────────────────────
    def test_atr_sl_mult_zero_is_error(self):
        p = StrategyParams(atr_sl_mult=0.0)
        issues = validate_config(p, RiskParams())
        assert any("atr_sl_mult" in i and "ERROR" in i for i in issues)

    def test_atr_tp_lt_sl_is_warning(self):
        p = StrategyParams(atr_sl_mult=3.0, atr_tp_mult=1.0)
        issues = validate_config(p, RiskParams())
        assert any("atr_tp" in i.lower() for i in issues)

    # ── Adaptive ATR ───────────────────────────────────────────────────
    def test_adaptive_atr_lo_ge_hi_pct_is_error(self):
        p = StrategyParams(atr_sl_adaptive=True, atr_sl_lo_pct=0.8, atr_sl_hi_pct=0.3)
        issues = validate_config(p, RiskParams())
        assert any("atr_sl_lo_pct" in i and "ERROR" in i for i in issues)

    def test_adaptive_atr_lo_mult_ge_default_is_warning(self):
        p = StrategyParams(atr_sl_adaptive=True, atr_sl_lo_mult=3.0, atr_sl_mult=2.0)
        issues = validate_config(p, RiskParams())
        assert any("lo_mult" in i.lower() for i in issues)

    @pytest.mark.parametrize(
        "overrides",
        [
            {"atr_sl_adaptive": True, "atr_sl_lo_pct": float("nan")},
            {"atr_sl_adaptive": True, "atr_sl_hi_pct": 1.1},
            {"atr_sl_adaptive": True, "atr_sl_hi_mult": float("inf")},
            {"partial_tp_enable": True, "partial_tp1_r": float("nan")},
            {"min_edge_filter": True, "est_round_trip_cost_bps": float("nan")},
            {"trail_enable": True, "trail_be_r": float("nan")},
            {"regime_filter": True, "regime_consensus": float("nan")},
            {"regime_filter": True, "regime_lookback": 0},
        ],
    )
    def test_rejects_invalid_enabled_feature_controls(self, overrides):
        issues = validate_config(StrategyParams(**overrides), RiskParams())
        assert any(issue.startswith("ERROR") for issue in issues)

    # ── Partial TP ─────────────────────────────────────────────────────
    def test_partial_tp1_ge_tp2_is_error(self):
        p = StrategyParams(partial_tp_enable=True, partial_tp1_r=3.0, partial_tp2_r=2.0)
        issues = validate_config(p, RiskParams())
        assert any("partial_tp" in i.lower() and "ERROR" in i for i in issues)

    def test_partial_tp1_pct_zero_is_error(self):
        p = StrategyParams(partial_tp_enable=True, partial_tp1_pct=0.0)
        issues = validate_config(p, RiskParams())
        assert any("partial_tp1_pct" in i and "ERROR" in i for i in issues)

    def test_partial_tp1_pct_one_is_error(self):
        p = StrategyParams(partial_tp_enable=True, partial_tp1_pct=1.0)
        issues = validate_config(p, RiskParams())
        assert any("partial_tp1_pct" in i and "ERROR" in i for i in issues)

    # ── Risk params ────────────────────────────────────────────────────
    def test_risk_per_trade_above_10pct_is_warning(self):
        rp = RiskParams(risk_per_trade=0.25)
        issues = validate_config(StrategyParams(), rp)
        assert any("risk_per_trade" in i for i in issues)

    def test_max_daily_loss_above_20pct_is_warning(self):
        rp = RiskParams(max_daily_loss=0.50)
        issues = validate_config(StrategyParams(), rp)
        assert any("max_daily_loss" in i for i in issues)

    def test_max_portfolio_heat_above_10pct_is_warning(self):
        rp = RiskParams(max_portfolio_heat=0.25)
        issues = validate_config(StrategyParams(), rp)
        assert any("max_portfolio_heat" in i for i in issues)

    @pytest.mark.parametrize(
        "overrides",
        [
            {"risk_per_trade": 0},
            {"risk_per_trade": float("nan")},
            {"max_open_trades": 0},
            {"max_daily_loss": 0},
            {"max_total_dd": -0.01},
            {"min_rrr": 0},
            {"max_symbol_daily_loss": float("inf")},
            {"corr_discount": 1.1},
            {"max_portfolio_heat": -0.01},
            {"max_consec_losses": -1},
            {"consec_loss_cooldown": -1},
            {"adx_size_scale": True, "adx_threshold_ref": 0},
            {"adx_size_scale": True, "adx_size_scale_max": float("nan")},
            {"adx_size_scale": True, "adx_size_scale_max": 0.5},
        ],
    )
    def test_rejects_invalid_risk_controls(self, overrides):
        issues = validate_config(StrategyParams(), RiskParams(**overrides))
        assert any(issue.startswith("ERROR") for issue in issues)

    # ── Raise on error ─────────────────────────────────────────────────
    def test_raises_on_error_level(self):
        p = StrategyParams(ema_fast=50, ema_slow=20)  # ERROR
        with pytest.raises(ConfigError):
            validate_config(p, RiskParams(), raise_on_error=True)

    def test_no_raise_on_warning_only(self):
        p = StrategyParams(rsi_ob_trending=60, rsi_ob=65)  # WARNING only
        # Should not raise
        validate_config(p, RiskParams(), raise_on_error=True)


class TestHTFAdx:
    def test_htf_adx_column_present_when_enabled(self):
        """With htf_adx=True, add_indicators should produce a 4h-smoothed adx column."""
        from tests.conftest import _make_ohlcv
        from strategy.indicators import add_indicators
        p = StrategyParams(htf_adx=True)
        df = add_indicators(_make_ohlcv(500, seed=1), p)
        # adx column should be present and have lower variance than 1h ADX
        assert "adx" in df.columns
        assert df["adx"].dropna().std() >= 0   # just verify it runs

    def test_htf_adx_smoother_than_1h_adx(self):
        """HTF ADX should change less frequently (forward-fill creates constant runs)."""
        from tests.conftest import _make_ohlcv
        from strategy.indicators import add_indicators
        df_raw = _make_ohlcv(1000, trend=0.001, vol=0.005, seed=3)
        df_htf = add_indicators(df_raw, StrategyParams(htf_adx=True))
        df_1h  = add_indicators(df_raw, StrategyParams(htf_adx=False))
        # 4h ADX is constant within each 4h block (forward-filled) → more unchanged bars
        unchanged_htf = (df_htf["adx"].diff().abs() < 1e-10).mean()
        unchanged_1h  = (df_1h["adx"].diff().abs() < 1e-10).mean()
        assert unchanged_htf > unchanged_1h, (
            "HTF ADX should have more unchanged bars (forward-fill) than 1h ADX"
        )


class TestExecutionConfig:
    def _issues(self, **overrides):
        values = {
            "order_type": "limit", "poll_interval_sec": 60,
            "entry_order_ttl_sec": 300, "pending_close_ttl_sec": 300,
            "slippage_bps": 5.0, "taker_fee_bps": 5.5,
            "maker_fee_bps": 2.0, "funding_bps": 1.0,
        }
        values.update(overrides)
        return validate_execution_config(**values)

    @pytest.mark.parametrize(
        "overrides",
        [
            {"order_type": "stop"},
            {"poll_interval_sec": 0},
            {"entry_order_ttl_sec": -1},
            {"pending_close_ttl_sec": 0},
            {"slippage_bps": -1},
            {"taker_fee_bps": float("nan")},
            {"funding_bps": "bad"},
        ],
    )
    def test_rejects_invalid_execution_controls(self, overrides):
        assert any(issue.startswith("ERROR") for issue in self._issues(**overrides))

    def test_raises_when_requested(self):
        with pytest.raises(ConfigError):
            validate_execution_config("stop", 60, 300, 300, 5, 5.5, 2, 1,
                                      raise_on_error=True)
