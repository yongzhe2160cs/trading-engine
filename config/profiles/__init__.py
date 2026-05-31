"""
Configuration profiles for the trading engine.

A *profile* is a named bundle of overrides applied on top of the defaults in
``config.settings``.  Each profile module in this package exposes up to four
plain ``dict`` overrides — kept as pure data so they can be imported without
pulling in ``config.settings`` (avoids a circular import):

    STRATEGY   – fields of ``config.settings.StrategyParams``
    RISK       – fields of ``config.settings.RiskParams``
    TSMOM      – keys of ``config.settings.TSMOM_DEPLOY_PARAMS``
    EXECUTION  – module-level globals (e.g. SLIPPAGE_BPS, ORDER_TYPE, TESTNET)

``config.settings.apply_profile(name)`` reads these and mutates the live
singletons in place.  Selecting a profile is therefore as simple as::

    TRADER_PROFILE=conservative python run_tsmom_live.py
    python run_backtest.py --profile aggressive

The built-in profiles:

    conservative – lower vol target, shorter lookback, tighter stops/risk
    aggressive   – higher vol target, longer lookback, looser stops/risk
    testnet      – tiny position sizes for safe testnet validation
"""

from __future__ import annotations

from dataclasses import dataclass, field
from importlib import import_module

# Built-in profile names (also the importable module stems in this package).
PROFILE_NAMES: tuple[str, ...] = ("conservative", "aggressive", "testnet")


@dataclass(frozen=True)
class Profile:
    """A resolved profile: a name, a human description, and four override dicts."""

    name: str
    description: str
    strategy: dict = field(default_factory=dict)
    risk: dict = field(default_factory=dict)
    tsmom: dict = field(default_factory=dict)
    execution: dict = field(default_factory=dict)


def get_profile(name: str) -> Profile:
    """
    Load a profile by name. Raises ``ValueError`` for an unknown profile so
    callers fail fast on a typo'd ``--profile`` / ``TRADER_PROFILE``.
    """
    key = (name or "").strip().lower()
    if key not in PROFILE_NAMES:
        raise ValueError(
            f"Unknown profile {name!r}. Available profiles: {', '.join(PROFILE_NAMES)}"
        )
    mod = import_module(f"{__name__}.{key}")
    return Profile(
        name=key,
        description=getattr(mod, "DESCRIPTION", ""),
        strategy=dict(getattr(mod, "STRATEGY", {})),
        risk=dict(getattr(mod, "RISK", {})),
        tsmom=dict(getattr(mod, "TSMOM", {})),
        execution=dict(getattr(mod, "EXECUTION", {})),
    )
