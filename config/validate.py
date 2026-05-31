"""
Configuration validation for StrategyParams and RiskParams.

Call validate_config() early in any entry-point script to catch
misconfiguration before any order hits the exchange.
"""
from __future__ import annotations
import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from config.settings import StrategyParams, RiskParams


class ConfigError(ValueError):
    """Raised when validate_config finds ERROR-level issues and raise_on_error=True."""


def _is_finite_number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def validate_execution_config(
    order_type: str,
    poll_interval_sec: int,
    entry_order_ttl_sec: int,
    pending_close_ttl_sec: int,
    slippage_bps: float,
    taker_fee_bps: float,
    maker_fee_bps: float,
    funding_bps: float,
    raise_on_error: bool = False,
) -> list[str]:
    """Validate live execution controls before constructing a trading loop."""
    issues: list[str] = []

    def err(msg: str) -> None:
        issues.append(f"ERROR: {msg}")
        if raise_on_error:
            raise ConfigError(msg)

    if order_type not in {"limit", "market"}:
        err(f"order_type ({order_type!r}) must be 'limit' or 'market'")
    for name, value in {
        "poll_interval_sec": poll_interval_sec,
        "entry_order_ttl_sec": entry_order_ttl_sec,
        "pending_close_ttl_sec": pending_close_ttl_sec,
    }.items():
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            err(f"{name} ({value!r}) must be a positive integer")
    for name, value in {
        "slippage_bps": slippage_bps,
        "taker_fee_bps": taker_fee_bps,
        "maker_fee_bps": maker_fee_bps,
        "funding_bps": funding_bps,
    }.items():
        if not _is_finite_number(value) or value < 0:
            err(f"{name} ({value!r}) must be finite and non-negative")
    return issues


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

    # ── Foundational strategy shape ───────────────────────────────────
    # Validate fields used by comparisons below first so malformed values fail
    # closed with a useful report instead of raising incidental TypeErrors.
    shape_errors_before = len(issues)
    for name in (
        "ema_fast", "ema_slow", "ema_trend", "rsi_period", "atr_period",
        "volume_ma", "adx_period", "vol_filter_lookback",
    ):
        value = getattr(p, name)
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            err(f"{name} ({value!r}) must be a positive integer")
    for name in ("max_hold_bars", "cooldown_bars"):
        value = getattr(p, name)
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            err(f"{name} ({value!r}) must be a non-negative integer")
    for name in (
        "rsi_os", "rsi_ob", "rsi_os_trending", "rsi_ob_trending",
        "atr_sl_mult", "atr_tp_mult", "adx_threshold", "adx_strong_mult",
    ):
        value = getattr(p, name)
        if not _is_finite_number(value):
            err(f"{name} ({value!r}) must be finite")
    for name in ("rsi_os", "rsi_ob", "rsi_os_trending", "rsi_ob_trending"):
        value = getattr(p, name)
        if _is_finite_number(value) and not 0 <= value <= 100:
            err(f"{name} ({value!r}) must be in [0, 100]")
    if _is_finite_number(p.adx_threshold) and p.adx_threshold < 0:
        err(f"adx_threshold ({p.adx_threshold!r}) must be >= 0")
    if _is_finite_number(p.adx_strong_mult) and p.adx_strong_mult <= 0:
        err(f"adx_strong_mult ({p.adx_strong_mult!r}) must be > 0")
    vol_filter_pct = getattr(p, "vol_filter_pct", 0.80)
    if not _is_finite_number(vol_filter_pct) or not 0 < vol_filter_pct < 1:
        err(f"vol_filter_pct ({vol_filter_pct!r}) must be finite and in (0, 1)")
    if getattr(p, "entry_mode", "cross") not in {"cross", "state"}:
        err(f"entry_mode ({p.entry_mode!r}) must be 'cross' or 'state'")
    if getattr(p, "long_only", False) and getattr(p, "short_only", False):
        err("long_only and short_only cannot both be enabled")
    if len(issues) > shape_errors_before:
        return issues

    # ── EMA consistency ───────────────────────────────────────────────
    if p.ema_fast >= p.ema_slow:
        err(f"ema_fast ({p.ema_fast}) must be < ema_slow ({p.ema_slow})")
    if p.ema_slow >= p.ema_trend:
        warn(f"ema_slow ({p.ema_slow}) should be < ema_trend ({p.ema_trend}) "
             "for the trend filter to be effective")

    # ── RSI bounds ─────────────────────────────────────────────────────
    if p.rsi_os >= p.rsi_ob:
        err(f"rsi_os ({p.rsi_os}) must be < rsi_ob ({p.rsi_ob})")
    rsi_ob_t = getattr(p, "rsi_ob_trending", p.rsi_ob)
    rsi_os_t = getattr(p, "rsi_os_trending", p.rsi_os)
    if rsi_ob_t <= p.rsi_ob:
        warn(f"rsi_ob_trending ({rsi_ob_t}) should be > rsi_ob ({p.rsi_ob}) "
             "— regime adaptation has no effect")
    if rsi_os_t >= p.rsi_os:
        warn(f"rsi_os_trending ({rsi_os_t}) should be < rsi_os ({p.rsi_os}) "
             "— regime adaptation has no effect")

    # ── ATR multipliers ────────────────────────────────────────────────
    if p.atr_sl_mult <= 0:
        err(f"atr_sl_mult ({p.atr_sl_mult}) must be > 0")
    if p.atr_tp_mult <= 0:
        err(f"atr_tp_mult ({p.atr_tp_mult}) must be > 0")
    if p.atr_tp_mult < p.atr_sl_mult:
        warn(f"atr_tp_mult ({p.atr_tp_mult}) < atr_sl_mult ({p.atr_sl_mult}) "
             "gives R:R < 1 — strategy will likely be unprofitable")

    # ── Adaptive ATR ───────────────────────────────────────────────────
    if getattr(p, "atr_sl_adaptive", False):
        lo_pct  = getattr(p, "atr_sl_lo_pct",  0.33)
        hi_pct  = getattr(p, "atr_sl_hi_pct",  0.67)
        lo_mult = getattr(p, "atr_sl_lo_mult",  1.5)
        hi_mult = getattr(p, "atr_sl_hi_mult",  2.5)
        if not all(_is_finite_number(value) for value in (lo_pct, hi_pct)):
            err("atr_sl_lo_pct and atr_sl_hi_pct must be finite")
        elif not (0 <= lo_pct < hi_pct <= 1):
            err(f"atr_sl_lo_pct ({lo_pct}) must be < atr_sl_hi_pct ({hi_pct})")
        if not all(_is_finite_number(value) and value > 0 for value in (lo_mult, hi_mult)):
            err("atr_sl_lo_mult and atr_sl_hi_mult must be finite and > 0")
        elif lo_mult >= p.atr_sl_mult:
            warn(f"atr_sl_lo_mult ({lo_mult}) should be < atr_sl_mult ({p.atr_sl_mult}) "
                 "for low-vol tightening to have effect")
        if _is_finite_number(hi_mult) and hi_mult <= p.atr_sl_mult:
            warn(f"atr_sl_hi_mult ({hi_mult}) should be > atr_sl_mult ({p.atr_sl_mult}) "
                 "for high-vol widening to have effect")

    # ── Partial TP ─────────────────────────────────────────────────────
    if getattr(p, "partial_tp_enable", False):
        tp1_r  = getattr(p, "partial_tp1_r",  1.5)
        tp2_r  = getattr(p, "partial_tp2_r",  2.0)
        tp1_pc = getattr(p, "partial_tp1_pct", 0.5)
        if not all(_is_finite_number(value) and value > 0 for value in (tp1_r, tp2_r)):
            err("partial TP reward multiples must be finite and > 0")
        elif tp1_r >= tp2_r:
            err(f"partial_tp1_r ({tp1_r}) must be < partial_tp2_r ({tp2_r})")
        if not _is_finite_number(tp1_pc) or not 0 < tp1_pc < 1:
            err(f"partial_tp1_pct ({tp1_pc}) must be in the open interval (0, 1)")

    # ── Minimum net-edge filter ────────────────────────────────────────
    if getattr(p, "min_edge_filter", False):
        cm = getattr(p, "min_edge_cost_mult", 6.0)
        ec = getattr(p, "est_round_trip_cost_bps", 12.0)
        if not _is_finite_number(cm) or cm <= 0:
            err(f"min_edge_cost_mult ({cm}) must be > 0 when min_edge_filter is on")
        if not _is_finite_number(ec) or ec < 0:
            err(f"est_round_trip_cost_bps ({ec}) must be >= 0")
        if _is_finite_number(cm) and cm >= 25:
            warn(f"min_edge_cost_mult ({cm}) is very high — it likely blocks most "
                 "real-data entries (only synthetic high-vol bars survive)")

    # ── Trailing stop ──────────────────────────────────────────────────
    if getattr(p, "trail_enable", False):
        if not _is_finite_number(getattr(p, "trail_be_r", 1.0)) or p.trail_be_r <= 0:
            err("trail_be_r must be > 0")
        if not _is_finite_number(getattr(p, "trail_atr_mult", 1.0)) or p.trail_atr_mult <= 0:
            err("trail_atr_mult must be > 0")

    # ── Regime filter ──────────────────────────────────────────────────
    if getattr(p, "regime_filter", False):
        cons = getattr(p, "regime_consensus", 0.75)
        lb   = getattr(p, "regime_lookback",  48)
        if not _is_finite_number(cons) or not 0 < cons <= 1.0:
            err(f"regime_consensus ({cons}) must be in (0, 1]")
        if not isinstance(lb, int) or isinstance(lb, bool) or lb <= 0:
            err(f"regime_lookback ({lb!r}) must be a positive integer")
        elif lb < 10:
            warn(f"regime_lookback ({lb}) is very short — may be noisy")

    # ── Risk params ────────────────────────────────────────────────────
    if not _is_finite_number(rp.risk_per_trade) or rp.risk_per_trade <= 0:
        err(f"risk_per_trade ({rp.risk_per_trade!r}) must be finite and > 0")
    elif rp.risk_per_trade > 0.10:
        warn(f"risk_per_trade ({rp.risk_per_trade:.1%}) > 10% — review before going live")
    if not isinstance(rp.max_open_trades, int) or isinstance(rp.max_open_trades, bool) \
            or rp.max_open_trades <= 0:
        err(f"max_open_trades ({rp.max_open_trades!r}) must be a positive integer")
    for name in ("max_daily_loss", "max_total_dd", "min_rrr", "max_symbol_daily_loss"):
        value = getattr(rp, name)
        if not _is_finite_number(value) or value <= 0:
            err(f"{name} ({value!r}) must be finite and > 0")
    if _is_finite_number(rp.max_daily_loss) and rp.max_daily_loss > 0.20:
        warn(f"max_daily_loss ({rp.max_daily_loss:.1%}) > 20% — review before going live")
    if _is_finite_number(rp.max_total_dd) and rp.max_total_dd > 0.50:
        warn(f"max_total_dd ({rp.max_total_dd:.1%}) > 50% — review before going live")
    if not _is_finite_number(rp.corr_discount) or not (0 <= rp.corr_discount <= 1):
        err(f"corr_discount ({rp.corr_discount!r}) must be finite and in [0, 1]")
    mh = getattr(rp, "max_portfolio_heat", 0)
    if not _is_finite_number(mh) or mh < 0:
        err(f"max_portfolio_heat ({mh!r}) must be finite and >= 0")
    elif mh > 0.10:
        warn(f"max_portfolio_heat ({mh:.1%}) > 10% — portfolio could sustain very large losses")
    if not isinstance(rp.max_consec_losses, int) or isinstance(rp.max_consec_losses, bool) \
            or rp.max_consec_losses < 0:
        err(f"max_consec_losses ({rp.max_consec_losses!r}) must be a non-negative integer")
    if not isinstance(rp.consec_loss_cooldown, int) or isinstance(rp.consec_loss_cooldown, bool) \
            or rp.consec_loss_cooldown < 0:
        err(f"consec_loss_cooldown ({rp.consec_loss_cooldown!r}) must be a non-negative integer")
    if getattr(rp, "adx_size_scale", False):
        if not _is_finite_number(rp.adx_threshold_ref) or rp.adx_threshold_ref <= 0:
            err(f"adx_threshold_ref ({rp.adx_threshold_ref!r}) must be finite and > 0")
        if not _is_finite_number(rp.adx_size_scale_max) or rp.adx_size_scale_max < 1:
            err(f"adx_size_scale_max ({rp.adx_size_scale_max!r}) must be finite and >= 1")

    # ── Cross-param consistency ────────────────────────────────────────
    if getattr(p, "adx_filter", False) and getattr(p, "adx_threshold", 25) > 50:
        warn(f"adx_threshold ({p.adx_threshold}) > 50 will block almost all entries "
             "— verify this is intentional")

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

    errors   = [i for i in issues if i.startswith("ERROR")]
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
