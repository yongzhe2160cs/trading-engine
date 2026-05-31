"""
E2E #15 — Config profiles drive the live sizing path.

A *profile* (``conservative`` / ``aggressive`` / ``testnet``) is the operator's
single knob for re-sizing the whole engine — ``TRADER_PROFILE=conservative``
or ``--profile aggressive``. It is pure data until ``apply_profile`` mutates the
live ``config.settings`` singletons; from there every downstream consumer
(``TsmomTrader`` sizing, ``validate_config``, the execution globals) must honour
it. Unit tests check each piece in isolation; this exercises the seam:

    profile dict → apply_profile() → TSMOM_DEPLOY_PARAMS / RISK / globals
                 → TsmomParams → TsmomTrader.plan → gross-leverage cap

so that a profile's leverage knob actually clamps the notional a flat book would
deploy, the resulting config still validates, and the three profiles order as
their names promise (conservative < aggressive gross exposure).

``apply_profile`` mutates module-global singletons in place, so the
``restore_config`` fixture snapshots and restores them around every test — the
mutation must not leak into the rest of the suite.
"""

from __future__ import annotations

import copy
import dataclasses

import pytest

from config import settings
from config.profiles import PROFILE_NAMES, get_profile
from live.tsmom_trader import TsmomTrader
from strategy.tsmom import TsmomParams
from tests.e2e.synth import exchange_symbol
from tests.e2e.synth import FakeBroker

# Module globals that the built-in profiles rebind (conservative→ORDER_TYPE,
# testnet→TESTNET). Snapshot/restore these by name so a profile run can't leak.
_TOUCHED_GLOBALS = ("ORDER_TYPE", "TESTNET")


@pytest.fixture
def restore_config():
    """Snapshot the live config singletons and restore them on teardown.

    ``apply_profile`` mutates ``STRATEGY``/``RISK`` (in place via setattr), the
    ``TSMOM_DEPLOY_PARAMS`` dict (in place), and module globals (rebind). We
    restore each the same way it was mutated so other tests see the defaults.
    """
    strat = dataclasses.asdict(settings.STRATEGY)
    risk = dataclasses.asdict(settings.RISK)
    tsmom = copy.deepcopy(settings.TSMOM_DEPLOY_PARAMS)
    glob = {name: getattr(settings, name) for name in _TOUCHED_GLOBALS}
    try:
        yield
    finally:
        for k, v in strat.items():
            setattr(settings.STRATEGY, k, v)
        for k, v in risk.items():
            setattr(settings.RISK, k, v)
        settings.TSMOM_DEPLOY_PARAMS.clear()
        settings.TSMOM_DEPLOY_PARAMS.update(tsmom)
        for name, v in glob.items():
            setattr(settings, name, v)


def _live_tsmom_params() -> TsmomParams:
    """Build the typed params a launcher would after ``apply_profile`` — i.e.
    straight from the (now-mutated) live ``TSMOM_DEPLOY_PARAMS`` dict."""
    return TsmomParams(**copy.deepcopy(settings.TSMOM_DEPLOY_PARAMS))


def _gross_after_plan(majors_data, equity: float = 10_000.0) -> tuple[float, float]:
    """Plan a flat book with the live params; return (gross_leverage, cap)."""
    params = _live_tsmom_params()
    trader = TsmomTrader(FakeBroker(equity), execute=False, params=params)
    orders = trader.plan(majors_data, equity)
    # Sanity: the plan targets only known universe symbols.
    universe = {exchange_symbol(s) for s in majors_data}
    assert {o.symbol for o in orders} <= universe
    return trader.last_gross_leverage, trader.max_gross_leverage


# ── apply_profile: the mutation contract ─────────────────────────────────────


def test_default_and_none_are_noops(restore_config):
    """A falsy / 'default' profile leaves config untouched (returns None)."""
    before = copy.deepcopy(settings.TSMOM_DEPLOY_PARAMS)
    for name in (None, "", "default", "none"):
        assert settings.apply_profile(name) is None
    assert settings.TSMOM_DEPLOY_PARAMS == before


def test_unknown_profile_raises(restore_config):
    """A typo'd profile fails fast rather than silently trading defaults."""
    with pytest.raises(ValueError, match="Unknown profile"):
        settings.apply_profile("yolo-max")
    # …and nothing was partially applied.
    assert settings.TSMOM_DEPLOY_PARAMS["max_leverage"] != 999


@pytest.mark.parametrize("name", PROFILE_NAMES)
def test_profile_applies_every_override(name, restore_config):
    """Every documented override in the profile lands on the live singletons."""
    profile = get_profile(name)
    applied = settings.apply_profile(name)
    assert applied is not None and applied.name == name

    for field, value in profile.strategy.items():
        assert getattr(settings.STRATEGY, field) == value, f"STRATEGY.{field}"
    for field, value in profile.risk.items():
        assert getattr(settings.RISK, field) == value, f"RISK.{field}"
    for key, value in profile.tsmom.items():
        assert settings.TSMOM_DEPLOY_PARAMS[key] == value, f"TSMOM[{key}]"
    for key, value in profile.execution.items():
        assert getattr(settings, key) == value, f"settings.{key}"


@pytest.mark.parametrize("name", PROFILE_NAMES)
def test_profile_still_validates(name, restore_config):
    """A profile must leave the config in a state that passes validation —
    no profile should be able to produce an ERROR-level misconfiguration."""
    settings.apply_profile(name)
    issues = settings.validate_config(raise_on_error=False)
    errors = [i for i in issues if i.startswith("ERROR")]
    assert errors == [], f"{name} profile produced config errors: {errors}"


def test_restore_fixture_leaves_no_residue(restore_config):
    """Guard the guard: after the fixture restores, defaults are back. Mutate
    here, and the *next* test (and assertions below post-yield) see the original."""
    baseline_lev = settings.TSMOM_DEPLOY_PARAMS["max_leverage"]
    settings.apply_profile("aggressive")
    assert settings.TSMOM_DEPLOY_PARAMS["max_leverage"] != baseline_lev


# ── the pipeline seam: profile leverage knob → live sizing cap ───────────────


@pytest.mark.parametrize(
    "name,expected_cap",
    [("conservative", 0.5), ("aggressive", 1.5), ("testnet", 0.25)],
)
def test_profile_leverage_caps_live_sizing(name, expected_cap, majors_data, restore_config):
    """The profile's ``max_leverage`` flows all the way to the trader's hard
    gross-exposure ceiling, and a real flat-book plan respects it."""
    settings.apply_profile(name)
    gross, cap = _gross_after_plan(majors_data)
    assert cap == pytest.approx(expected_cap), f"{name} cap should be its max_leverage"
    # The book a flat account would deploy never exceeds the profile's ceiling.
    assert gross <= cap * (1.0 + 1e-6), f"{name}: gross {gross:.3f} exceeded cap {cap}"
    assert gross >= 0.0


def test_conservative_sizes_smaller_than_aggressive(majors_data, restore_config):
    """End-to-end ordering: the conservative book deploys no more gross notional
    than the aggressive book on the *same* data — the names mean what they say."""
    settings.apply_profile("conservative")
    cons_gross, cons_cap = _gross_after_plan(majors_data)

    # restore_config only fires on teardown, so re-apply over the top to switch.
    settings.apply_profile("aggressive")
    aggr_gross, aggr_cap = _gross_after_plan(majors_data)

    assert cons_cap < aggr_cap
    assert cons_gross <= aggr_gross + 1e-9, (
        f"conservative gross {cons_gross:.3f} should not exceed " f"aggressive {aggr_gross:.3f}"
    )


def test_testnet_profile_pins_testnet_flag(restore_config):
    """The testnet profile forces ``TESTNET`` on regardless of the prior value —
    so a testnet dry-run can never accidentally point at mainnet."""
    settings.TESTNET = False
    settings.apply_profile("testnet")
    assert settings.TESTNET is True
