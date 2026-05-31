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
from datetime import date
from config.settings import RISK as R, CORR_GROUP
from utils.logger import get_logger

log = get_logger("risk")


def _is_finite_number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


@dataclass
class Position:
    symbol:       str
    side:         str          # "long" | "short"
    entry:        float
    sl:           float
    tp:           float
    size:         float        # in base currency
    entry_time:   object = None
    sl_dist:      float = 0.0  # original stop distance (1R)
    best_price:   float = 0.0  # best price since entry (max for long, min for short)
    be_triggered: bool = False # True once SL has been moved to breakeven


@dataclass
class RiskManager:
    params:          object = field(default_factory=lambda: R)
    equity:          float  = 10_000.0   # updated externally
    _peak_equity:    float  = field(init=False)
    _daily_start:    float  = field(init=False)
    _day:            date   = field(init=False, default=None)
    _halted:         bool   = field(init=False, default=False)
    open_positions:  dict   = field(default_factory=dict)   # symbol → Position
    # Per-symbol daily P&L tracking (dollar amounts)
    _symbol_daily_pnl:    dict = field(default_factory=dict)
    # Consecutive-loss counter
    _consec_losses:       int  = field(init=False, default=0)

    def __post_init__(self):
        self._peak_equity  = self.equity
        self._daily_start  = self.equity
        if not _is_finite_number(self.equity) or self.equity <= 0:
            self._halted = True
            log.error(f"Invalid initial equity {self.equity}; trading halted")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update_equity(self, new_equity: float) -> None:
        if not _is_finite_number(new_equity) or new_equity <= 0:
            self._halted = True
            log.error(f"Invalid equity update {new_equity}; trading halted")
            return
        today = date.today()
        if self._day != today:
            self._daily_start = new_equity
            self._symbol_daily_pnl.clear()   # reset per-symbol P&L at day start
            self._day = today
        self.equity = new_equity
        self._peak_equity = max(self._peak_equity, new_equity)

    def record_trade_pnl(self, symbol: str, pnl: float) -> None:
        """Call after each closed trade to update per-symbol P&L and streak counter."""
        if not _is_finite_number(pnl):
            self._halted = True
            log.error(f"Invalid realised PnL for {symbol}: {pnl}; trading halted")
            return
        self._symbol_daily_pnl[symbol] = self._symbol_daily_pnl.get(symbol, 0.0) + pnl

    def record_trade_result(self, pnl: float) -> None:
        """Update consecutive-loss counter. Call after every completed trade."""
        if not _is_finite_number(pnl):
            self._halted = True
            log.error(f"Invalid realised PnL result: {pnl}; trading halted")
            return
        if pnl > 0:
            self._consec_losses = 0
        else:
            self._consec_losses += 1

    def can_trade(self, symbol: str | None = None) -> tuple[bool, str]:
        """Return (True, '') if trading is allowed, or (False, reason) otherwise."""
        if self._halted:
            return False, "manual halt"
        if not all(_is_finite_number(value) and value > 0
                   for value in (self.equity, self._daily_start, self._peak_equity)):
            self._halted = True
            return False, "invalid equity state"

        # Daily loss circuit-breaker
        daily_loss = (self.equity - self._daily_start) / self._daily_start
        if daily_loss < -self.params.max_daily_loss:
            self._halted = True
            log.warning(f"[red]CIRCUIT BREAKER: daily loss {daily_loss:.1%} > limit {self.params.max_daily_loss:.1%}[/red]")
            return False, "daily loss limit"

        # Max drawdown circuit-breaker
        dd = (self._peak_equity - self.equity) / self._peak_equity
        if dd > self.params.max_total_dd:
            self._halted = True
            log.warning(f"[red]CIRCUIT BREAKER: drawdown {dd:.1%} > limit {self.params.max_total_dd:.1%}[/red]")
            return False, "max drawdown"

        # Concurrent positions (portfolio-wide)
        if len(self.open_positions) >= self.params.max_open_trades:
            return False, "max open trades"

        # Portfolio heat circuit-breaker
        heat = self.portfolio_heat
        if not math.isfinite(heat):
            self._halted = True
            return False, "invalid open position risk"
        max_heat = getattr(self.params, "max_portfolio_heat", None)
        if max_heat and max_heat > 0 and heat >= max_heat:
            return False, f"portfolio heat {heat:.1%} ≥ {max_heat:.1%}"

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
        entry:     float,
        sl:        float,
        symbol:    str   | None = None,
        adx_value: float | None = None,
    ) -> float:
        """
        Calculate position size in base-currency units.

        Adjustments applied in order:
          1. Correlation discount  — reduce when a correlated position is open
          2. ADX-strength scaling  — increase size proportionally to trend strength
        Returns 0.0 if stop distance is zero.
        """
        if not all(_is_finite_number(value) for value in (entry, sl, self.equity)):
            return 0.0
        if adx_value is not None and not _is_finite_number(adx_value):
            return 0.0
        stop_dist = abs(entry - sl)
        if stop_dist == 0:
            return 0.0
        risk_amount = self.equity * self.params.risk_per_trade

        # Correlation discount
        if symbol is not None:
            discount = getattr(self.params, "corr_discount", 0.0)
            if discount > 0:
                n_corr = sum(
                    1 for sym in self.open_positions
                    if sym != symbol and sym in CORR_GROUP and symbol in CORR_GROUP
                )
                if n_corr > 0:
                    factor = max(0.1, 1.0 - n_corr * discount)
                    risk_amount *= factor
                    log.debug(f"Correlation discount {factor:.0%} applied for {symbol}")

        # ADX-strength scaling: size up proportionally to trend strength
        if adx_value is not None and getattr(self.params, "adx_size_scale", False):
            adx_ref  = getattr(self.params, "adx_threshold_ref",  25.0)
            max_mult = getattr(self.params, "adx_size_scale_max",  1.5)
            if adx_ref > 0 and adx_value > adx_ref:
                scale = min(max_mult, adx_value / adx_ref)
                risk_amount *= scale
                log.debug(f"ADX scaling {scale:.2f}× (ADX={adx_value:.1f}, ref={adx_ref})")

        size = risk_amount / stop_dist
        return math.floor(size * 10_000) / 10_000

    def check_rrr(self, entry: float, sl: float, tp: float, side: str) -> bool:
        """Reject trades whose reward-to-risk ratio is below the minimum."""
        if not all(_is_finite_number(value) for value in (entry, sl, tp)):
            return False
        if side == "long":
            if not sl < entry < tp:
                return False
        elif side == "short":
            if not tp < entry < sl:
                return False
        else:
            return False
        risk   = abs(entry - sl)
        reward = abs(tp - entry)
        if risk == 0:
            return False
        rrr = reward / risk
        if rrr < self.params.min_rrr - 0.01:  # small epsilon for float precision
            log.debug(f"Trade rejected: RRR {rrr:.2f} < {self.params.min_rrr}")
            return False
        return True

    def register_position(self, pos: Position) -> None:
        self.open_positions[pos.symbol] = pos

    def close_position(self, symbol: str) -> Position | None:
        return self.open_positions.pop(symbol, None)

    def resume(self) -> None:
        """Manually re-enable trading after halt (e.g., next day)."""
        self._halted = False
        log.info("Risk manager: trading resumed")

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

    def restore_snapshot(self, snapshot: dict) -> bool:
        """Restore persisted circuit-breaker state without discarding defaults."""
        if not isinstance(snapshot, dict):
            log.error("Risk snapshot rejected: expected a mapping")
            return False
        if not snapshot:
            return True
        try:
            equity_values = (
                snapshot.get("equity", self.equity),
                snapshot.get("peak_equity", self._peak_equity),
                snapshot.get("daily_start", self._daily_start),
            )
            if not all(_is_finite_number(value) and value > 0 for value in equity_values):
                raise ValueError("equity values must be finite and positive")
            equity, peak_equity, daily_start = map(float, equity_values)
            peak_equity = max(peak_equity, equity)
            saved_day = snapshot.get("day")
            restored_day = date.fromisoformat(saved_day) if saved_day else self._day
            halted = snapshot.get("halted", self._halted)
            if not isinstance(halted, bool):
                raise ValueError("halted must be a boolean")
            symbol_daily_pnl_raw = dict(snapshot.get("symbol_daily_pnl", {}))
            if not all(_is_finite_number(pnl) for pnl in symbol_daily_pnl_raw.values()):
                raise ValueError("symbol PnL values must be finite")
            symbol_daily_pnl = {
                str(symbol): float(pnl) for symbol, pnl in symbol_daily_pnl_raw.items()
            }
            consec_losses = snapshot.get("consec_losses", 0)
            if not isinstance(consec_losses, int) or isinstance(consec_losses, bool) \
                    or consec_losses < 0:
                raise ValueError("consec_losses must be a non-negative integer")
        except (TypeError, ValueError, OverflowError) as e:
            log.error(f"Risk snapshot rejected: {e}")
            return False
        self.equity = equity
        self._peak_equity = peak_equity
        self._daily_start = daily_start
        self._day = restored_day
        self._halted = halted
        self._symbol_daily_pnl = symbol_daily_pnl
        self._consec_losses = consec_losses
        return True

    # ------------------------------------------------------------------
    # Convenience properties
    # ------------------------------------------------------------------

    @property
    def portfolio_heat(self) -> float:
        """Total open risk as a fraction of equity: sum(sl_dist * size) / equity."""
        if self.equity <= 0:
            return 0.0
        total_risk = 0.0
        for pos in self.open_positions.values():
            if not all(_is_finite_number(value) and value >= 0
                       for value in (pos.sl_dist, pos.size)):
                return float("inf")
            total_risk += pos.sl_dist * pos.size
        return total_risk / self.equity

    @property
    def drawdown(self) -> float:
        return ((self._peak_equity - self.equity) / self._peak_equity
                if self._peak_equity > 0 else 0.0)

    @property
    def daily_pnl_pct(self) -> float:
        return ((self.equity - self._daily_start) / self._daily_start
                if self._daily_start > 0 else 0.0)
