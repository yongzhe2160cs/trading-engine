"""
Tests for configuration profiles and the zero-arg config validator.

Profiles mutate module-level singletons in config.settings, so every test that
calls apply_profile() runs under the ``restore_config`` fixture which snapshots
and restores those singletons to avoid leaking state into the rest of the suite.
"""

from __future__ import annotations

import copy
import dataclasses
import importlib

import pytest

import config.settings as settings
from config.profiles import PROFILE_NAMES, Profile, get_profile
from config.validate import ConfigError


@pytest.fixture
def restore_config():
    """Snapshot and restore the mutable config singletons around a test."""
    strat = dataclasses.replace(settings.STRATEGY)
    risk = dataclasses.replace(settings.RISK)
    tsmom = copy.deepcopy(settings.TSMOM_DEPLOY_PARAMS)
    order_type = settings.ORDER_TYPE
    testnet = settings.TESTNET
    try:
        yield
    finally:
        for f in dataclasses.fields(strat):
            setattr(settings.STRATEGY, f.name, getattr(strat, f.name))
        for f in dataclasses.fields(risk):
            setattr(settings.RISK, f.name, getattr(risk, f.name))
        settings.TSMOM_DEPLOY_PARAMS.clear()
        settings.TSMOM_DEPLOY_PARAMS.update(tsmom)
        settings.ORDER_TYPE = order_type
        settings.TESTNET = testnet


# ── Profile loading ────────────────────────────────────────────────────────
class TestProfileLoading:
    def test_all_builtin_profiles_load(self):
        for name in PROFILE_NAMES:
            p = get_profile(name)
            assert isinstance(p, Profile)
            assert p.name == name
            assert p.description  # non-empty human description

    def test_unknown_profile_raises(self):
        with pytest.raises(ValueError, match="Unknown profile"):
            get_profile("turbo")

    def test_name_is_case_insensitive(self):
        assert get_profile("Conservative").name == "conservative"

    def test_overrides_reference_real_fields(self):
        """Every override key must exist on its target so a typo fails loudly."""
        strat_fields = {f.name for f in dataclasses.fields(settings.STRATEGY)}
        risk_fields = {f.name for f in dataclasses.fields(settings.RISK)}
        tsmom_keys = set(settings.TSMOM_DEPLOY_PARAMS)
        for name in PROFILE_NAMES:
            p = get_profile(name)
            assert set(p.strategy) <= strat_fields, name
            assert set(p.risk) <= risk_fields, name
            assert set(p.tsmom) <= tsmom_keys, name
            assert set(p.execution) <= set(vars(settings)), name


# ── apply_profile ────────────────────────────────────────────────────────────
class TestApplyProfile:
    def test_none_and_default_are_noops(self, restore_config):
        before = dataclasses.replace(settings.RISK)
        assert settings.apply_profile(None) is None
        assert settings.apply_profile("") is None
        assert settings.apply_profile("default") is None
        assert settings.RISK.risk_per_trade == before.risk_per_trade

    def test_conservative_tightens_risk(self, restore_config):
        p = settings.apply_profile("conservative")
        assert p is not None and p.name == "conservative"
        assert settings.RISK.risk_per_trade == 0.005
        assert settings.RISK.max_total_dd == 0.07
        assert settings.STRATEGY.atr_sl_mult == 1.5
        assert settings.TSMOM_DEPLOY_PARAMS["target_vol"] == 0.10
        assert settings.TSMOM_DEPLOY_PARAMS["max_leverage"] == 0.5

    def test_aggressive_loosens_risk(self, restore_config):
        settings.apply_profile("aggressive")
        assert settings.RISK.risk_per_trade == 0.02
        assert settings.STRATEGY.atr_sl_mult == 2.5
        assert settings.TSMOM_DEPLOY_PARAMS["target_vol"] == 0.30

    def test_testnet_forces_testnet_and_tiny_size(self, restore_config):
        settings.apply_profile("testnet")
        assert settings.TESTNET is True
        assert settings.RISK.risk_per_trade == 0.002
        assert settings.RISK.max_open_trades == 1

    def test_unknown_profile_raises(self, restore_config):
        with pytest.raises(ValueError):
            settings.apply_profile("nope")

    def test_bad_field_raises(self, restore_config, monkeypatch):
        bad = Profile(name="bad", description="x", strategy={"does_not_exist": 1})
        # apply_profile does `from config.profiles import get_profile` at call
        # time, so patching the attribute on config.profiles is what takes effect.
        import config.profiles as profiles_mod

        monkeypatch.setattr(profiles_mod, "get_profile", lambda n: bad)
        with pytest.raises(ValueError, match="unknown StrategyParams field"):
            settings.apply_profile("bad")


# ── Zero-arg validate_config ─────────────────────────────────────────────────
class TestValidateConfig:
    def test_defaults_have_no_errors(self):
        issues = settings.validate_config(raise_on_error=False)
        errors = [i for i in issues if i.startswith("ERROR")]
        assert errors == [], errors

    def test_default_call_does_not_raise(self):
        # The documented one-liner: must not raise on the shipped defaults.
        settings.validate_config()

    def test_all_profiles_validate_clean(self, restore_config):
        for name in PROFILE_NAMES:
            settings.apply_profile(name)
            issues = settings.validate_config(raise_on_error=False)
            errors = [i for i in issues if i.startswith("ERROR")]
            assert errors == [], f"{name}: {errors}"

    def test_bad_tsmom_param_raises(self, restore_config):
        settings.TSMOM_DEPLOY_PARAMS["target_vol"] = 5.0  # out of (0, 2)
        with pytest.raises(ConfigError):
            settings.validate_config(raise_on_error=True)

    def test_bad_tsmom_param_collected_without_raise(self, restore_config):
        settings.TSMOM_DEPLOY_PARAMS["lookback"] = 0
        issues = settings.validate_config(raise_on_error=False)
        assert any("lookback" in i and i.startswith("ERROR") for i in issues)

    def test_bad_order_type_flagged(self, restore_config):
        settings.ORDER_TYPE = "iceberg"
        issues = settings.validate_config(raise_on_error=False)
        assert any("ORDER_TYPE" in i for i in issues)


# ── Environment auto-apply ───────────────────────────────────────────────────
class TestEnvProfile:
    def test_trader_profile_env_applies_on_import(self, monkeypatch):
        monkeypatch.setenv("TRADER_PROFILE", "conservative")
        mod = importlib.reload(settings)
        try:
            assert mod.RISK.risk_per_trade == 0.005
            assert mod.TSMOM_DEPLOY_PARAMS["target_vol"] == 0.10
        finally:
            monkeypatch.delenv("TRADER_PROFILE", raising=False)
            importlib.reload(settings)

    def test_no_env_leaves_defaults(self, monkeypatch):
        monkeypatch.delenv("TRADER_PROFILE", raising=False)
        mod = importlib.reload(settings)
        assert mod.RISK.risk_per_trade == 0.01
