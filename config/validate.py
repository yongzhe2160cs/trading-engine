"""
Configuration validation for StrategyParams and RiskParams.

Call validate_config() early in any entry-point script to catch
misconfiguration before any order hits the exchange.
"""

from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from config.settings import StrategyParams, RiskParams


class ConfigError(ValueError):
    """Raised when validate_config finds ERROR-level issues and raise_on_error=True."""


def validate_config(
    p: "StrategyParams",
    rp: "RiskParams",
    raise_on_error: bool = False,
) -> list[str]:
    """
    Validate parameter combinations. Returns a list of issue strings,
    each prefixed with 'ERROR:' or 'WARNING:'.

    If raise_on_error=True, raises ConfigError on the first ERROR.
    """
    issues: list[str] = []

    def err(msg: str) -> None:
        issues.append(f"ERROR: {msg}")
        if raise_on_error:
            raise ConfigError(msg)

    def warn(msg: str) -> None:
        issues.append(f"WARNING: {msg}")

    # ── EMA consistency ───────────────────────────────────────────────
    if p.ema_fast >= p.ema_slow:
        err(f"ema_fast ({p.ema_fast}) must be < ema_slow ({p.ema_slow})")
    if p.ema_slow >= p.ema_trend:
        warn(
            f"ema_slow ({p.ema_slow}) should be < ema_trend ({p.ema_trend}) "
            "for the trend filter to be effective"
        )

    # ── RSI bounds ─────────────────────────────────────────────────────
    if p.rsi_os >= p.rsi_ob:
        err(f"rsi_os ({p.rsi_os}) must be < rsi_ob ({p.rsi_ob})")
    rsi_ob_t = getattr(p, "rsi_ob_trending", p.rsi_ob)
    rsi_os_t = getattr(p, "rsi_os_trending", p.rsi_os)
    if rsi_ob_t <= p.rsi_ob:
        warn(
            f"rsi_ob_trending ({rsi_ob_t}) should be > rsi_ob ({p.rsi_ob}) "
            "— regime adaptation has no effect"
        )
    if rsi_os_t >= p.rsi_os:
        warn(
            f"rsi_os_trending ({rsi_os_t}) should be < rsi_os ({p.rsi_os}) "
            "— regime adaptation has no effect"
        )

    # ── ATR multipliers ────────────────────────────────────────────────
    if p.atr_sl_mult <= 0:
        err(f"atr_sl_mult ({p.atr_sl_mult}) must be > 0")
    if p.atr_tp_mult <= 0:
        err(f"atr_tp_mult ({p.atr_tp_mult}) must be > 0")
    if p.atr_tp_mult < p.atr_sl_mult:
        warn(
            f"atr_tp_mult ({p.atr_tp_mult}) < atr_sl_mult ({p.atr_sl_mult}) "
            "gives R:R < 1 — strategy will likely be unprofitable"
        )

    # ── Adaptive ATR ───────────────────────────────────────────────────
    if getattr(p, "atr_sl_adaptive", False):
        lo_pct = getattr(p, "atr_sl_lo_pct", 0.33)
        hi_pct = getattr(p, "atr_sl_hi_pct", 0.67)
        lo_mult = getattr(p, "atr_sl_lo_mult", 1.5)
        hi_mult = getattr(p, "atr_sl_hi_mult", 2.5)
        if lo_pct >= hi_pct:
            err(f"atr_sl_lo_pct ({lo_pct}) must be < atr_sl_hi_pct ({hi_pct})")
        if lo_mult >= p.atr_sl_mult:
            warn(
                f"atr_sl_lo_mult ({lo_mult}) should be < atr_sl_mult ({p.atr_sl_mult}) "
                "for low-vol tightening to have effect"
            )
        if hi_mult <= p.atr_sl_mult:
            warn(
                f"atr_sl_hi_mult ({hi_mult}) should be > atr_sl_mult ({p.atr_sl_mult}) "
                "for high-vol widening to have effect"
            )

    # ── Partial TP ─────────────────────────────────────────────────────
    if getattr(p, "partial_tp_enable", False):
        tp1_r = getattr(p, "partial_tp1_r", 1.5)
        tp2_r = getattr(p, "partial_tp2_r", 2.0)
        tp1_pc = getattr(p, "partial_tp1_pct", 0.5)
        if tp1_r >= tp2_r:
            err(f"partial_tp1_r ({tp1_r}) must be < partial_tp2_r ({tp2_r})")
        if not (0 < tp1_pc < 1):
            err(f"partial_tp1_pct ({tp1_pc}) must be in the open interval (0, 1)")

    # ── Minimum net-edge filter ────────────────────────────────────────
    if getattr(p, "min_edge_filter", False):
        cm = getattr(p, "min_edge_cost_mult", 6.0)
        ec = getattr(p, "est_round_trip_cost_bps", 12.0)
        if cm <= 0:
            err(f"min_edge_cost_mult ({cm}) must be > 0 when min_edge_filter is on")
        if ec < 0:
            err(f"est_round_trip_cost_bps ({ec}) must be >= 0")
        if cm >= 25:
            warn(
                f"min_edge_cost_mult ({cm}) is very high — it likely blocks most "
                "real-data entries (only synthetic high-vol bars survive)"
            )

    # ── Trailing stop ──────────────────────────────────────────────────
    if getattr(p, "trail_enable", False):
        if getattr(p, "trail_be_r", 1.0) <= 0:
            err("trail_be_r must be > 0")
        if getattr(p, "trail_atr_mult", 1.0) <= 0:
            err("trail_atr_mult must be > 0")

    # ── Regime filter ──────────────────────────────────────────────────
    if getattr(p, "regime_filter", False):
        cons = getattr(p, "regime_consensus", 0.75)
        lb = getattr(p, "regime_lookback", 48)
        if not (0 < cons <= 1.0):
            err(f"regime_consensus ({cons}) must be in (0, 1]")
        if lb < 10:
            warn(f"regime_lookback ({lb}) is very short — may be noisy")

    # ── Risk params ────────────────────────────────────────────────────
    if not (0 < rp.risk_per_trade <= 0.10):
        warn(
            f"risk_per_trade ({rp.risk_per_trade:.1%}) is outside [0, 10%] "
            "— review before going live"
        )
    if rp.max_daily_loss <= 0 or rp.max_daily_loss > 0.20:
        warn(f"max_daily_loss ({rp.max_daily_loss:.1%}) is outside (0, 20%]")
    mh = getattr(rp, "max_portfolio_heat", 0)
    if mh > 0.10:
        warn(f"max_portfolio_heat ({mh:.1%}) > 10% — portfolio could sustain very large losses")

    # ── Cross-param consistency ────────────────────────────────────────
    if getattr(p, "adx_filter", False) and getattr(p, "adx_threshold", 25) > 50:
        warn(
            f"adx_threshold ({p.adx_threshold}) > 50 will block almost all entries "
            "— verify this is intentional"
        )

    return issues


def print_validation_report(p: "StrategyParams", rp: "RiskParams") -> bool:
    """
    Print a human-readable validation report. Returns True if no ERRORs.
    """
    from utils.logger import get_logger

    log = get_logger("config")

    issues = validate_config(p, rp)
    if not issues:
        log.info("[green]Config validation: OK — no issues found[/green]")
        return True

    errors = [i for i in issues if i.startswith("ERROR")]
    warnings = [i for i in issues if i.startswith("WARNING")]
    for w in warnings:
        log.warning(f"[yellow]{w}[/yellow]")
    for e in errors:
        log.error(f"[red]{e}[/red]")

    if errors:
        log.error(f"[red]{len(errors)} error(s) found — fix before going live[/red]")
        return False
    log.info(f"[yellow]{len(warnings)} warning(s) found — review before going live[/yellow]")
    return True
