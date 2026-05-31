"""
Risk manager: position sizing + circuit breakers.

Position size formula
---------------------
  risk_amount  = equity * risk_per_trade          (e.g. 1 % of equity)
  stop_dist    = abs(entry - sl_price)
  contracts    = risk_amount / stop_dist           (in quote currency units)

This ensures that if the stop is hit, we lose exactly risk_per_trade % of equity.
"""

from __future__ import annotations
import math
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Optional
import numpy as np
from config.settings import RISK as R, CORR_GROUP
from config.settings import RiskParams
from utils.logger import get_logger
from utils.obs_log import log_event

log = get_logger("risk")

# Component tag for the structured circuit-breaker events this manager emits
# (see utils.obs_log + GET /api/logs?component=risk). Only the *latching*
# breaker trips and resume are logged — they fire once and are irreversible
# without an operator resume, so they carry the audit weight; the soft
# per-call gates (heat/open-trades/consec-loss) are intentionally not logged
# to avoid flooding the trail on every can_trade() call.
_OBS = "risk"


def historical_var(returns, confidence: float = 0.95) -> float:
    """One-period Value-at-Risk via historical simulation.

    Returns the magnitude (a non-negative fraction) of the loss at the
    ``confidence`` quantile of the empirical return distribution. A book with
    only gains in the left tail has zero VaR. NaNs are ignored; fewer than two
    observations returns 0.0.
    """
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    if r.size < 2:
        return 0.0
    q = np.percentile(r, (1.0 - confidence) * 100.0)
    return float(max(0.0, -q))


@dataclass
class Position:
    """An open position tracked by the risk manager and persisted across restarts.

    Attributes:
        symbol: Trading symbol.
        side: ``"long"`` or ``"short"``.
        entry: Entry fill price.
        sl: Current stop-loss level (may be trailed past entry).
        tp: Take-profit level.
        size: Position size in base currency.
        entry_time: Timestamp the position was opened.
        sl_dist: Original stop distance (1R), for heat and trailing math.
        best_price: Best price seen since entry (max for long, min for short).
        be_triggered: True once the stop has been moved to breakeven.
    """

    symbol: str
    side: str  # "long" | "short"
    entry: float
    sl: float
    tp: float
    size: float  # in base currency
    entry_time: object = None
    sl_dist: float = 0.0  # original stop distance (1R)
    best_price: float = 0.0  # best price since entry (max for long, min for short)
    be_triggered: bool = False  # True once SL has been moved to breakeven


@dataclass
class RiskManager:
    """Position sizing and circuit breakers, shared by backtest and live.

    Holds the live equity, peak/daily references, open positions, and streak
    counters, and enforces the risk limits in ``RiskParams`` (daily-loss, max
    drawdown, per-symbol daily loss, portfolio heat, and consecutive-loss
    breakers). Sizing applies a correlation discount and ADX-strength scaling so
    a stop-out costs ~``risk_per_trade`` of equity. The same instance type is
    used in both the backtest engine and the live trader so risk logic cannot
    diverge between them.
    """

    params: RiskParams = field(default_factory=lambda: R)
    equity: float = 10_000.0  # updated externally
    _peak_equity: float = field(init=False)
    _daily_start: float = field(init=False)
    _day: Optional[date] = field(init=False, default=None)
    _halted: bool = field(init=False, default=False)
    open_positions: dict = field(default_factory=dict)  # symbol → Position
    # Per-symbol daily P&L tracking (dollar amounts)
    _symbol_daily_pnl: dict = field(default_factory=dict)
    # Consecutive-loss counter
    _consec_losses: int = field(init=False, default=0)
    # --- dynamic-risk overlay state ---
    _last_var: float = field(init=False, default=0.0)
    _derisk_state: str = field(init=False, default="full")

    def __post_init__(self):
        self._peak_equity = self.equity
        self._daily_start = self.equity

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update_equity(self, new_equity: float) -> None:
        """Update tracked equity and roll daily/peak references.

        On a new calendar day, resets the daily-start reference and clears
        per-symbol daily P&L (so the daily-loss breakers measure today only).
        Always updates the running peak used for the drawdown breaker.

        The day boundary is **UTC**, matching the rest of the system (the
        alerter's daily summary, Bybit funding settlement, and the daemon's
        rebalance hour are all UTC). Using a local-time boundary here would
        misalign the daily-loss breaker window with the day it measures on any
        host not set to UTC.

        Args:
            new_equity: The latest account equity.
        """
        today = datetime.now(timezone.utc).date()
        if self._day != today:
            self._daily_start = new_equity
            self._symbol_daily_pnl.clear()  # reset per-symbol P&L at day start
            self._day = today
        self.equity = new_equity
        self._peak_equity = max(self._peak_equity, new_equity)
        self._update_derisk(new_equity)

    # ------------------------------------------------------------------
    # Dynamic-risk overlays (all opt-in via RiskParams; no-ops when off)
    # ------------------------------------------------------------------

    def mark_to_market(self, mtm_equity: float) -> None:
        """Update the high-water mark and drawdown-de-risk state from a
        mark-to-market equity reading WITHOUT changing realised ``equity``
        (which drives position sizing). Call this every bar with open-position
        MTM so de-risking reacts to unrealised drawdown, not just closes."""
        if mtm_equity > self._peak_equity:
            self._peak_equity = mtm_equity
        self._update_derisk(mtm_equity)

    def set_var(self, var: float) -> None:
        """Record the latest estimated 1-day portfolio VaR (positive fraction)."""
        self._last_var = max(0.0, float(var))

    def var_scale(self) -> float:
        """Multiplier (≤1) that brings projected VaR back to ``var_limit``."""
        if not getattr(self.params, "var_enable", False):
            return 1.0
        limit = getattr(self.params, "var_limit", 0.0)
        if limit <= 0 or self._last_var <= limit:
            return 1.0
        return limit / self._last_var

    def _update_derisk(self, eq: float) -> None:
        """Graduated drawdown de-risk state machine with HWM-reset hysteresis."""
        if not getattr(self.params, "dd_scale_enable", False):
            self._derisk_state = "full"
            return
        peak = self._peak_equity
        dd = (peak - eq) / peak if peak > 0 else 0.0
        hard = getattr(self.params, "dd_hard", 0.15)
        soft = getattr(self.params, "dd_soft", 0.10)
        if dd >= hard:
            self._derisk_state = "flat"
        elif dd >= soft and self._derisk_state == "full":
            self._derisk_state = "soft"
        # Full size only resumes once equity reclaims the high-water mark.
        if eq >= peak - 1e-9:
            self._derisk_state = "full"

    def drawdown_scale(self) -> float:
        """Size multiplier from the drawdown-de-risk state (1.0 / soft / 0.0)."""
        if not getattr(self.params, "dd_scale_enable", False):
            return 1.0
        if self._derisk_state == "flat":
            return 0.0
        if self._derisk_state == "soft":
            return getattr(self.params, "dd_soft_scale", 0.50)
        return 1.0

    def derisk_flat(self) -> bool:
        """True when the drawdown overlay says go flat (close & stop trading)."""
        if not getattr(self.params, "dd_scale_enable", False):
            return False
        return self._derisk_state == "flat"

    def vol_regime_scale(self, vol_rank: float | None) -> float:
        """Size multiplier from the realized-vol percentile regime."""
        if not getattr(self.params, "vol_regime_enable", False) or vol_rank is None:
            return 1.0
        if vol_rank != vol_rank:  # NaN
            return 1.0
        hi_pct = getattr(self.params, "vol_regime_hi_pct", 0.75)
        lo_pct = getattr(self.params, "vol_regime_lo_pct", 0.25)
        cap = getattr(self.params, "vol_regime_cap", 2.0)
        if vol_rank >= hi_pct:
            scale = getattr(self.params, "vol_regime_hi_scale", 0.50)
        elif vol_rank <= lo_pct:
            scale = getattr(self.params, "vol_regime_lo_scale", 1.50)
        else:
            scale = 1.0
        return min(scale, cap)

    def record_trade_pnl(self, symbol: str, pnl: float) -> None:
        """Call after each closed trade to update per-symbol P&L and streak counter."""
        self._symbol_daily_pnl[symbol] = self._symbol_daily_pnl.get(symbol, 0.0) + pnl

    def record_trade_result(self, pnl: float) -> None:
        """Update consecutive-loss counter. Call after every completed trade."""
        if pnl > 0:
            self._consec_losses = 0
        else:
            self._consec_losses += 1

    def can_trade(self, symbol: str | None = None) -> tuple[bool, str]:
        """Return (True, '') if trading is allowed, or (False, reason) otherwise."""
        if self._halted:
            return False, "manual halt"

        # Daily loss circuit-breaker. Guard the denominator: a non-positive
        # day-start reference (a corrupt restored snapshot, or a zero-equity
        # account) carries no meaningful loss ratio, so skip rather than divide
        # by zero — a breaker that *raises* would crash the daemon's guarded
        # path and fail open. Mirrors the portfolio_heat / _update_derisk guards.
        if self._daily_start > 0:
            daily_loss = (self.equity - self._daily_start) / self._daily_start
            if daily_loss < -self.params.max_daily_loss:
                self._halted = True
                log.warning(
                    f"[red]CIRCUIT BREAKER: daily loss {daily_loss:.1%} > limit {self.params.max_daily_loss:.1%}[/red]"
                )
                log_event(
                    _OBS,
                    "breaker_tripped",
                    level="critical",
                    reason="daily loss limit",
                    daily_loss=round(daily_loss, 4),
                    limit=round(self.params.max_daily_loss, 4),
                    equity=round(self.equity, 2),
                    day_start=round(self._daily_start, 2),
                )
                return False, "daily loss limit"

        # Max drawdown circuit-breaker (same denominator guard as above).
        dd = (self._peak_equity - self.equity) / self._peak_equity if self._peak_equity > 0 else 0.0
        if dd > self.params.max_total_dd:
            self._halted = True
            log.warning(
                f"[red]CIRCUIT BREAKER: drawdown {dd:.1%} > limit {self.params.max_total_dd:.1%}[/red]"
            )
            log_event(
                _OBS,
                "breaker_tripped",
                level="critical",
                reason="max drawdown",
                drawdown=round(dd, 4),
                limit=round(self.params.max_total_dd, 4),
                equity=round(self.equity, 2),
                peak_equity=round(self._peak_equity, 2),
            )
            return False, "max drawdown"

        # Concurrent positions (portfolio-wide)
        if len(self.open_positions) >= self.params.max_open_trades:
            return False, "max open trades"

        # Portfolio heat circuit-breaker
        max_heat = getattr(self.params, "max_portfolio_heat", None)
        if max_heat and max_heat > 0 and self.portfolio_heat >= max_heat:
            return False, f"portfolio heat {self.portfolio_heat:.1%} ≥ {max_heat:.1%}"

        # Consecutive-loss circuit-breaker
        max_cl = getattr(self.params, "max_consec_losses", 0)
        if max_cl and self._consec_losses >= max_cl:
            return False, f"consecutive losses: {self._consec_losses} ≥ {max_cl}"

        # Per-symbol daily loss limit
        if symbol is not None:
            max_sym = getattr(self.params, "max_symbol_daily_loss", None)
            if max_sym is not None and self.equity > 0:
                sym_loss = self._symbol_daily_pnl.get(symbol, 0.0)
                if sym_loss < -self.equity * max_sym:
                    return False, f"{symbol} daily loss limit"

        return True, ""

    def size_position(
        self,
        entry: float,
        sl: float,
        symbol: str | None = None,
        adx_value: float | None = None,
        vol_rank: float | None = None,
    ) -> float:
        """
        Calculate position size in base-currency units.

        Adjustments applied in order:
          1. Correlation discount  — reduce when a correlated position is open
          2. ADX-strength scaling  — increase size proportionally to trend strength
          3. Volatility-regime     — shrink in high-vol, grow in low-vol regimes
          4. Drawdown de-risk      — graduated cut (½ / flat) by drawdown band
          5. Portfolio-VaR cap     — proportional cut when 1-day VaR > limit
        Returns 0.0 if stop distance is zero (or de-risk says go flat).
        """
        stop_dist = abs(entry - sl)
        if stop_dist == 0:
            return 0.0
        risk_amount = self.equity * self.params.risk_per_trade

        # 1. Correlation discount. The legacy `corr_discount` and the
        #    `corr_combined_enable` overlay are the same mechanism — when a
        #    correlated name is already open, doubling up is discounted.
        if symbol is not None:
            if getattr(self.params, "corr_combined_enable", False):
                discount = getattr(self.params, "corr_combined_scale", 0.0)
            else:
                discount = getattr(self.params, "corr_discount", 0.0)
            if discount > 0:
                n_corr = sum(
                    1
                    for sym in self.open_positions
                    if sym != symbol and sym in CORR_GROUP and symbol in CORR_GROUP
                )
                if n_corr > 0:
                    factor = max(0.1, 1.0 - n_corr * discount)
                    risk_amount *= factor
                    log.debug(f"Correlation discount {factor:.0%} applied for {symbol}")

        # 2. ADX-strength scaling: size up proportionally to trend strength
        if adx_value is not None and getattr(self.params, "adx_size_scale", False):
            adx_ref = getattr(self.params, "adx_threshold_ref", 25.0)
            max_mult = getattr(self.params, "adx_size_scale_max", 1.5)
            if adx_ref > 0 and adx_value > adx_ref:
                scale = min(max_mult, adx_value / adx_ref)
                risk_amount *= scale
                log.debug(f"ADX scaling {scale:.2f}× (ADX={adx_value:.1f}, ref={adx_ref})")

        # 3. Volatility-regime sizing
        risk_amount *= self.vol_regime_scale(vol_rank)

        # 4. Drawdown-based de-risking
        risk_amount *= self.drawdown_scale()

        # 5. Portfolio-VaR proportional cap
        risk_amount *= self.var_scale()

        if risk_amount <= 0:
            return 0.0
        size = risk_amount / stop_dist
        return math.floor(size * 10_000) / 10_000

    def check_rrr(self, entry: float, sl: float, tp: float, side: str) -> bool:
        """Reject trades whose reward-to-risk ratio is below the minimum."""
        risk = abs(entry - sl)
        reward = abs(tp - entry)
        if risk == 0:
            return False
        rrr = reward / risk
        if rrr < self.params.min_rrr - 0.01:  # small epsilon for float precision
            log.debug(f"Trade rejected: RRR {rrr:.2f} < {self.params.min_rrr}")
            return False
        return True

    def register_position(self, pos: Position) -> None:
        """Track a newly opened position under its symbol."""
        self.open_positions[pos.symbol] = pos

    def close_position(self, symbol: str) -> Position | None:
        """Remove and return the open position for ``symbol`` (None if absent)."""
        return self.open_positions.pop(symbol, None)

    def resume(self) -> None:
        """Manually re-enable trading after halt (e.g., next day)."""
        was_halted = self._halted
        self._halted = False
        log.info("Risk manager: trading resumed")
        # Pair the resume with the breaker_tripped trail so an operator can see
        # the halt→resume span. Only log when it actually cleared a halt.
        if was_halted:
            log_event(_OBS, "breaker_resumed", level="warning", equity=round(self.equity, 2))

    def snapshot(self) -> dict:
        """Return durable circuit-breaker state for crash-safe persistence."""
        return {
            "equity": self.equity,
            "peak_equity": self._peak_equity,
            "daily_start": self._daily_start,
            "day": self._day.isoformat() if self._day else None,
            "halted": self._halted,
            "symbol_daily_pnl": dict(self._symbol_daily_pnl),
            "consec_losses": self._consec_losses,
        }

    def restore_snapshot(self, snapshot: dict) -> None:
        """Restore persisted circuit-breaker state without discarding defaults."""
        if not snapshot:
            return
        self.equity = float(snapshot.get("equity", self.equity))
        self._peak_equity = float(snapshot.get("peak_equity", self._peak_equity))
        self._daily_start = float(snapshot.get("daily_start", self._daily_start))
        saved_day = snapshot.get("day")
        self._day = date.fromisoformat(saved_day) if saved_day else self._day
        self._halted = bool(snapshot.get("halted", self._halted))
        self._symbol_daily_pnl = dict(snapshot.get("symbol_daily_pnl", {}))
        self._consec_losses = int(snapshot.get("consec_losses", 0))

    # ------------------------------------------------------------------
    # Convenience properties
    # ------------------------------------------------------------------

    @property
    def portfolio_heat(self) -> float:
        """Total open risk as a fraction of equity: sum(sl_dist * size) / equity."""
        if self.equity <= 0:
            return 0.0
        total_risk = sum(
            pos.sl_dist * pos.size for pos in self.open_positions.values() if pos.sl_dist > 0
        )
        return total_risk / self.equity

    @property
    def drawdown(self) -> float:
        """Current drawdown from peak equity, as a positive fraction."""
        if self._peak_equity <= 0:
            return 0.0
        return (self._peak_equity - self.equity) / self._peak_equity

    @property
    def daily_pnl_pct(self) -> float:
        """Today's P&L as a fraction of the day-start equity (signed)."""
        if self._daily_start <= 0:
            return 0.0
        return (self.equity - self._daily_start) / self._daily_start
