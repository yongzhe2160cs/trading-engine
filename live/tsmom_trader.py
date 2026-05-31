"""Guarded daily-rebalance executor for the validated TSMOM strategy.

Sizing pipeline (all layers default to the historical equal-weight / full-size
behaviour, so existing callers are unaffected):

  1. **Portfolio weights** — how equity is split across the per-asset TSMOM
     sleeves. ``equal`` (the shipped default) gives each active sleeve
     ``1/N`` of capital; ``mvo`` (minimum-variance) and ``risk-parity``
     (inverse-vol) re-weight the sleeves using ``analysis.portfolio_opt`` on the
     *same* sleeve return streams the portfolio backtest uses.
  2. **Dynamic-risk overlays** (opt-in via ``dynamic_risk=True``) — a single
     gross-exposure multiplier composed from the shared ``RiskManager``
     overlays so live and backtest risk logic cannot diverge:
       * vol-regime   — realised-vol top quartile → ×0.5, bottom quartile → ×1.5
       * drawdown     — book drawdown ≥10% → ×0.5, ≥15% → flat
       * correlation  — when ≥2 correlated sleeves (BTC/ETH/SOL cluster) signal
                        together, discount the combined exposure
     The book equity curve the overlays react to is reconstructed from the
     weighted sleeve returns, so the trader needs no external state.

Execution (opt-in via ``maker_first=True``)
  By default every rebalance leg crosses the spread as a market (taker) order.
  With ``maker_first`` the trader instead rests a passive PostOnly limit on the
  near side of the book, re-quoting the unfilled remainder up to
  ``maker_attempts`` times (waiting ``maker_wait_seconds`` between attempts) and
  only crossing as a taker for whatever is still unfilled at the end. This
  captures the maker fee/rebate and avoids the spread on the fills that rest —
  the +0.20–0.36 Sharpe edge the execution study measured — while the bounded
  fallback caps the adverse-selection cost of a limit that never fills. The
  market path is unchanged when ``maker_first=False`` (the shipped default).
"""

from __future__ import annotations

import dataclasses
import logging
import math
import time
from dataclasses import dataclass
from typing import Any, Callable, cast

import pandas as pd

from analysis.portfolio_opt import build_weights, sleeve_returns
from config.settings import CORR_GROUP, TSMOM_DEPLOY_PARAMS, RiskParams
from execution.broker import Broker, PositionStatus
from risk.manager import RiskManager, historical_var
from strategy.tsmom import TsmomParams, latest_target_positions, book_vol_scalar
from utils.obs_log import log_event

log = logging.getLogger(__name__)

# Component tag for the structured decision-path events this trader emits
# (see utils.obs_log + GET /api/logs?component=tsmom_trader).
_OBS = "tsmom_trader"

# Single source of truth: the live momentum book reads its parameters from
# config.settings.TSMOM_DEPLOY_PARAMS (and any active profile override) rather
# than hardcoding them here. cast() keeps the typed TsmomParams happy with the
# loosely-typed config dict (see analysis.tsmom_gate for the same pattern).
DEPLOY = TsmomParams(**cast("dict[str, Any]", TSMOM_DEPLOY_PARAMS))

# --sizing-mode value → analysis.portfolio_opt weighting scheme.
SIZING_MODES = ("equal", "mvo", "risk-parity")
_SCHEME = {"mvo": "mvo", "risk-parity": "risk_parity"}

# Contracts below this are treated as fully executed (float / lot-size noise).
_SIZE_TOL = 1e-4


def _order_fill_price(order: dict | None) -> float | None:
    """Average fill price from a CCXT order dict (``average`` then ``price``),
    or ``None`` when neither is populated. Used to attribute taker slippage from
    the market order's own response without an extra quote round-trip."""
    if not order:
        return None
    for key in ("average", "price"):
        try:
            val = order.get(key)
        except AttributeError:
            return None
        if val:
            try:
                return float(val)
            except (TypeError, ValueError):
                continue
    return None


def default_risk_params() -> RiskParams:
    """RiskParams with the three live overlays the task wires on (vol-regime,
    drawdown, correlation). VaR stays off — it needs a tuned ``var_limit``."""
    return dataclasses.replace(
        RiskParams(),
        vol_regime_enable=True,
        dd_scale_enable=True,
        corr_combined_enable=True,
    )


@dataclass
class RebalanceOrder:
    symbol: str
    side: str
    size: float
    target_contracts: float
    current_contracts: float


class TsmomTrader:
    """Diff live contracts against TSMOM targets and optionally submit market orders."""

    def __init__(
        self,
        broker: Broker,
        execute: bool = False,
        *,
        sizing_mode: str = "equal",
        dynamic_risk: bool = False,
        params: TsmomParams | None = None,
        risk_params: RiskParams | None = None,
        weight_window: int = 720,
        w_max: float = 0.6,
        turnover_lambda: float = 0.0,
        maker_first: bool = False,
        maker_attempts: int = 3,
        maker_wait_seconds: float = 10.0,
        maker_max_chase_bps: float | None = None,
        maker_adverse_drift_bps: float | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        max_gross_leverage: float | None = None,
    ):
        if sizing_mode not in SIZING_MODES:
            raise ValueError(f"sizing_mode must be one of {SIZING_MODES}, got {sizing_mode!r}")
        self.broker = broker
        self.execute = execute
        self.sizing_mode = sizing_mode
        self.dynamic_risk = dynamic_risk
        self.params = params or DEPLOY
        self.risk_params = risk_params or default_risk_params()
        self.weight_window = weight_window
        self.w_max = w_max
        self.turnover_lambda = turnover_lambda
        self.maker_first = maker_first
        self.maker_attempts = max(int(maker_attempts), 0)
        self.maker_wait_seconds = max(float(maker_wait_seconds), 0.0)
        # Adverse-selection guards on the maker-first re-quote loop (both default
        # to off/no-op, so the PR #120 maker-first behaviour is unchanged):
        #   * maker_max_chase_bps — never rest the passive leg more than this many
        #     bps from the arrival mid (clamp; stop chasing a fast tape).
        #   * maker_adverse_drift_bps — if the mid drifts this far *against* the
        #     order, cross the remainder as a taker now instead of waiting out the
        #     full attempt budget.
        self.maker_max_chase_bps = (
            float(maker_max_chase_bps) if maker_max_chase_bps is not None else None
        )
        self.maker_adverse_drift_bps = (
            float(maker_adverse_drift_bps) if maker_adverse_drift_bps is not None else None
        )
        self._sleep = sleep_fn
        # Hard ceiling on total |notional| / equity. Defaults to the params'
        # max_leverage, which equal/optimiser weights already respect by
        # construction — so the cap is a safety net that only ever bites a
        # sizing/overlay/config bug, never normal operation.
        self.max_gross_leverage = (
            float(max_gross_leverage)
            if max_gross_leverage is not None
            else float(self.params.max_leverage)
        )
        # Populated by plan()/rebalance() for observability and testing.
        self.last_weights: dict[str, float] = {}
        self.last_overlays: dict[str, float] = {}
        self.last_risk_scale: float = 1.0
        # Book-level vol-target scalar applied to the last desired book (1.0 = off).
        self.last_book_leverage: float = 1.0
        # Per-rebalance fill attribution: aggregate maker/taker contracts plus a
        # per-leg breakdown (``legs``) carrying arrival mid, average fill price,
        # slippage-vs-arrival, attempts and the cross reason — the observability
        # the execution metrics table persists.
        self.last_fills: dict = {"maker": 0.0, "taker": 0.0, "legs": []}
        # Gross leverage of the most recent desired book (|notional| / equity).
        self.last_gross_leverage: float = 0.0

    def target_book(self, data: dict, equity: float) -> dict[str, float]:
        """Desired signed contracts per exchange symbol — the *full* target book.

        Unlike :meth:`plan` (which only emits the orders needed to move from the
        current to the target book), this returns every targeted symbol's desired
        holding, including those already on target. The daemon persists this as the
        authoritative book so a restart knows what it intends to hold.

        Shares :meth:`_desired_book` with :meth:`plan`, so the persisted book
        reflects the same sizing weights and dynamic-risk overlays that the
        executed orders move toward. With the shipped defaults (equal weight,
        ``dynamic_risk=False``) this reduces to ``equity / N`` per active sleeve.
        """
        book, _ = self._desired_book(data, equity)
        return book

    # ------------------------------------------------------------------
    # Sizing
    # ------------------------------------------------------------------
    def _sleeve_weights(self, symbols: list[str], rets: pd.DataFrame | None) -> dict[str, float]:
        """Capital weight per sleeve for the configured sizing mode.

        Falls back to equal weight when the optimiser cannot run (equal mode,
        <2 sleeves, or too little aligned sleeve-return history)."""
        n = max(len(symbols), 1)
        if self.sizing_mode == "equal" or rets is None or rets.shape[1] < 2:
            return {s: 1.0 / n for s in symbols}

        nrows = len(rets)
        window = min(self.weight_window, nrows)
        # rebalance=1 + low warmup so the *last* bar carries fresh weights from
        # the trailing window (the weight we'd hold live right now).
        warmup = min(window, max(nrows - 1, 1))
        weights_df = build_weights(
            rets,
            scheme=_SCHEME[self.sizing_mode],
            window=window,
            rebalance=1,
            warmup=warmup,
            w_max=self.w_max,
            turnover_lambda=self.turnover_lambda,
        )
        last = weights_df.iloc[-1]
        weights = {s: max(float(last.get(s, 0.0)), 0.0) for s in symbols}
        total = sum(weights.values())
        if total <= 0:
            return {s: 1.0 / n for s in symbols}
        return {s: v / total for s, v in weights.items()}

    # ------------------------------------------------------------------
    # Book-level vol targeting
    # ------------------------------------------------------------------
    def _book_vol_scale(self, rets: pd.DataFrame | None, weights: dict[str, float]) -> float:
        """Latest book-level leverage scalar for constant ex-ante portfolio vol.

        Reconstructs the weighted-sleeve book return (the same series the
        dynamic-risk overlays react to) and reads the most recent value of
        :func:`book_vol_scalar`. That value is contemporaneous on the last
        *completed* bar, so it uses only realised information available now —
        leak-free without a shift, unlike the backtest path which applies the
        series one bar lagged. Returns 1.0 when book targeting is off or there is
        too little sleeve history."""
        if self.params.book_target_vol is None or rets is None or rets.empty:
            return 1.0
        cur_w = pd.Series({s: weights.get(s, 0.0) for s in rets.columns})
        book_ret = (rets * cur_w).sum(axis=1)
        scalar = book_vol_scalar(
            book_ret,
            self.params.book_target_vol,
            self.params.book_vol_window,
            self.params.bars_per_year,
            self.params.book_lev_min,
            self.params.book_lev_max,
        )
        if scalar.empty:
            return 1.0
        return float(scalar.iloc[-1])

    # ------------------------------------------------------------------
    # Dynamic-risk overlays
    # ------------------------------------------------------------------
    def _risk_overlays(
        self,
        rets: pd.DataFrame | None,
        weights: dict[str, float],
        active: list[str],
    ) -> dict[str, float]:
        """Compose vol-regime, drawdown and correlation overlays into a single
        gross-exposure multiplier, reusing the shared ``RiskManager`` logic."""
        off = {
            "vol_regime": 1.0,
            "drawdown": 1.0,
            "correlation": 1.0,
            "var": 1.0,
            "combined": 1.0,
            "flat": False,
        }
        if rets is None or rets.empty:
            return off
        rp = self.risk_params

        # Reconstruct the book equity curve from the weighted sleeves.
        cur_w = pd.Series({s: weights.get(s, 0.0) for s in rets.columns})
        book_ret = (rets * cur_w).sum(axis=1)
        equity_curve = (1.0 + book_ret).cumprod()
        peak = float(equity_curve.cummax().iloc[-1])
        cur = float(equity_curve.iloc[-1])

        # Drawdown de-risk via the shared state machine (HWM = book peak).
        rm = RiskManager(params=rp, equity=peak)
        rm.mark_to_market(cur)
        dd_scale = rm.drawdown_scale()
        flat = rm.derisk_flat()

        # Vol-regime: percentile rank of recent realised book vol.
        vol_scale = rm.vol_regime_scale(self._vol_rank(book_ret, rp))

        # Correlation-aware combined sizing across the active cluster.
        corr_scale = self._correlation_scale(active, rp)

        # Portfolio VaR cap (empirical, opt-in).
        var_scale = 1.0
        if getattr(rp, "var_enable", False):
            rm.set_var(historical_var(book_ret, getattr(rp, "var_confidence", 0.95)))
            var_scale = rm.var_scale()

        combined = vol_scale * dd_scale * corr_scale * var_scale
        return {
            "vol_regime": float(vol_scale),
            "drawdown": float(dd_scale),
            "correlation": float(corr_scale),
            "var": float(var_scale),
            "combined": float(combined),
            "flat": bool(flat),
        }

    @staticmethod
    def _vol_rank(book_ret: pd.Series, rp: RiskParams) -> float | None:
        """Percentile of the latest realised vol within its own history."""
        window = getattr(rp, "vol_regime_window", 20)
        hist = getattr(rp, "vol_regime_hist", 252)
        realised = book_ret.rolling(window).std().dropna()
        if len(realised) < 2:
            return None
        recent = float(realised.iloc[-1])
        tail = realised.iloc[-hist:]
        return float((tail <= recent).mean())

    def _correlation_scale(self, active: list[str], rp: RiskParams) -> float:
        """Discount combined exposure when correlated sleeves signal together.

        Mirrors ``RiskManager``'s correlation discount: each *additional*
        correlated open name beyond the first cuts size by ``corr_combined_scale``
        (e.g. BTC+ETH both long → ×0.5), floored at 0.1."""
        if not getattr(rp, "corr_combined_enable", False):
            return 1.0
        correlated = [s for s in active if self._exchange_symbol(s) in CORR_GROUP]
        n_extra = max(len(correlated) - 1, 0)
        if n_extra <= 0:
            return 1.0
        discount = getattr(rp, "corr_combined_scale", 0.0)
        return max(0.1, 1.0 - n_extra * discount)

    # ------------------------------------------------------------------
    # Plan / execute
    # ------------------------------------------------------------------
    def _desired_book(self, data: dict, equity: float) -> tuple[dict[str, float], dict]:
        """Full desired signed-contract book keyed by exchange symbol, plus the
        raw target rows.

        Applies the configured sleeve weights and dynamic-risk overlays, and is
        shared by :meth:`plan` and :meth:`target_book` so the persisted book and
        the orders we execute toward it cannot diverge. As a side effect it
        records ``last_weights`` / ``last_overlays`` / ``last_risk_scale`` for
        observability."""
        targets = latest_target_positions(data, self.params)
        symbols = list(targets.keys())
        active = [s for s in symbols if abs(float(targets[s]["position"])) > 1e-9]

        book_vol_on = self.params.book_target_vol is not None
        rets: pd.DataFrame | None = None
        if self.sizing_mode != "equal" or self.dynamic_risk or book_vol_on:
            rets = sleeve_returns(data, self.params)
            if rets.empty:
                rets = None

        weights = self._sleeve_weights(symbols, rets)
        # Book-level vol scalar, composed *before* the dynamic-risk overlays so
        # those remain the cap of last resort. Reconstruct the weighted-sleeve
        # book return (same series the overlays use) and read the latest causal
        # scalar — leak-free because it uses only realised returns through the
        # last completed bar, which is exactly the live information set.
        book_lev_scale = self._book_vol_scale(rets, weights) if book_vol_on else 1.0
        overlays = self._risk_overlays(rets, weights, active) if self.dynamic_risk else {}
        risk_scale = float(overlays.get("combined", 1.0))
        flat = bool(overlays.get("flat", False))

        self.last_weights = weights
        self.last_overlays = overlays
        self.last_risk_scale = risk_scale
        self.last_book_leverage = book_lev_scale
        log.info(
            "plan: mode=%s dynamic_risk=%s weights=%s book_lev=%.3f risk_scale=%.3f flat=%s",
            self.sizing_mode,
            self.dynamic_risk,
            {s: round(w, 3) for s, w in weights.items()},
            book_lev_scale,
            risk_scale,
            flat,
        )

        book: dict[str, float] = {}
        notional: dict[str, float] = {}
        for data_symbol, target in targets.items():
            symbol = self._exchange_symbol(data_symbol)
            price = float(data[data_symbol]["close"].iloc[-1])
            # A corrupt/zero/NaN/inf close would otherwise ZeroDivisionError — or
            # silently size against garbage — on the live-money path. Treat a
            # non-positive/non-finite price as "cannot size this sleeve" and hold
            # it flat, matching the price guards on the execution path below.
            # Crucially we also zero its *notional* here: ``abs(0.0) * nan`` is
            # ``nan``, which would poison the gross-exposure sum and scale the
            # whole book (healthy legs included) to NaN in ``_cap_gross``.
            if flat or not math.isfinite(price) or price <= 0:
                if not flat:
                    log.warning(
                        "skipping %s: bad close price %r — holding sleeve flat",
                        data_symbol,
                        price,
                    )
                book[symbol] = 0.0
                notional[symbol] = 0.0
                continue
            capital = equity * weights.get(data_symbol, 0.0) * book_lev_scale * risk_scale
            desired = capital * float(target["position"]) / price
            book[symbol] = desired
            notional[symbol] = abs(desired) * price

        book = self._cap_gross(book, notional, equity)
        return book, targets

    def _cap_gross(
        self, book: dict[str, float], notional: dict[str, float], equity: float
    ) -> dict[str, float]:
        """Scale the whole book down so total |notional| ≤ ``max_gross_leverage``×equity.

        A proportional scale-down preserves the relative sleeve weights and signs,
        so a breach degrades exposure gracefully rather than dropping legs. Records
        ``last_gross_leverage`` and warns when the cap actually bites — which, given
        the sizing math, only happens on a sizing/overlay/config fault."""
        gross = sum(notional.values())
        self.last_gross_leverage = gross / equity if equity > 0 else 0.0
        cap = self.max_gross_leverage
        # A non-finite gross (e.g. a NaN/inf leaking through despite the per-leg
        # price guard) must never reach the scale step — ``x / nan`` would scale
        # every leg to NaN. Leave the book untouched rather than poison it.
        if not math.isfinite(gross):
            return book
        # 1e-9 slack so float noise at the boundary (normal books sit exactly at
        # the cap) never trips a spurious scale-down.
        if equity <= 0 or cap <= 0 or gross <= equity * cap * (1.0 + 1e-9):
            return book
        scale = (equity * cap) / gross
        log.warning(
            "gross-exposure cap engaged: %.2fx > %.2fx limit — scaling book by %.3f",
            self.last_gross_leverage,
            cap,
            scale,
        )
        self.last_gross_leverage = cap
        return {sym: contracts * scale for sym, contracts in book.items()}

    def plan(self, data: dict, equity: float) -> list[RebalanceOrder]:
        book, targets = self._desired_book(data, equity)
        orders = []
        for data_symbol in targets:
            symbol = self._exchange_symbol(data_symbol)
            state = self.broker.get_position_state(symbol)
            if state.status == PositionStatus.UNKNOWN:
                raise RuntimeError(f"{symbol}: exchange position state unavailable")
            pos = state.position or {}
            live_size = float(pos.get("contracts", 0) or 0)
            live_side = str(pos.get("side", "")).lower()
            current = -live_size if live_side in {"short", "sell"} else live_size
            desired = book[symbol]
            delta = desired - current
            if abs(delta) < 0.0001:
                continue
            orders.append(
                RebalanceOrder(
                    symbol=symbol,
                    side="buy" if delta > 0 else "sell",
                    size=abs(delta),
                    target_contracts=desired,
                    current_contracts=current,
                )
            )
        return orders

    @staticmethod
    def _exchange_symbol(symbol: str) -> str:
        parts = symbol.split("_")
        if len(parts) == 3 and parts[1] == parts[2]:
            return f"{parts[0]}/{parts[1]}:{parts[2]}"
        return symbol

    def rebalance(self, data: dict, equity: float) -> list[RebalanceOrder]:
        orders = self.plan(data, equity)
        self.last_fills = {"maker": 0.0, "taker": 0.0, "legs": []}
        if self.execute:
            for order in orders:
                self._execute_order(order)
        return orders

    # ------------------------------------------------------------------
    # Order execution (market by default; maker-first when enabled)
    # ------------------------------------------------------------------
    def _execute_order(self, order: RebalanceOrder) -> None:
        """Fill a single rebalance leg, raising ``RuntimeError`` on hard failure."""
        if not self.maker_first:
            if not self.broker.place_market_order(order.symbol, order.side, order.size):
                log_event(
                    _OBS,
                    "order_failed",
                    level="error",
                    symbol=order.symbol,
                    side=order.side,
                    size=float(order.size),
                    path="market",
                )
                raise RuntimeError(f"{order.symbol}: rebalance order failed")
            self.last_fills["taker"] += order.size
            # Record the leg for the executions table. The market path takes no
            # quote (unchanged behaviour), so arrival mid / slippage are unknown.
            self._record_leg(
                order,
                arrival_mid=None,
                avg_fill_price=None,
                slippage_vs_arrival_bps=None,
                maker_filled=0.0,
                taker_filled=float(order.size),
                attempts=0,
                crossed_reason="market",
            )
            return
        self._execute_maker_first(order)

    def _record_leg(
        self,
        order: RebalanceOrder,
        arrival_mid: float | None,
        avg_fill_price: float | None,
        slippage_vs_arrival_bps: float | None,
        maker_filled: float,
        taker_filled: float,
        attempts: int,
        crossed_reason: str,
    ) -> None:
        """Append one per-leg execution record to ``last_fills['legs']``."""
        leg = {
            "symbol": order.symbol,
            "side": order.side,
            "target_contracts": float(order.size),
            "arrival_mid": arrival_mid,
            "avg_fill_price": avg_fill_price,
            "slippage_vs_arrival_bps": slippage_vs_arrival_bps,
            "maker_filled": float(maker_filled),
            "taker_filled": float(taker_filled),
            "attempts": int(attempts),
            "crossed_reason": crossed_reason,
        }
        self.last_fills["legs"].append(leg)
        # Every executed leg (market or maker-first) funnels through here, so this
        # is the one place that captures the full fill outcome — maker/taker split,
        # slippage-vs-arrival and why we crossed — for the /api/logs audit trail.
        log_event(_OBS, "order_filled", **leg)

    def _execute_maker_first(self, order: RebalanceOrder) -> None:
        """Rest a passive PostOnly limit, re-quoting the remainder, then market.

        Crosses the spread (market fallback) only for whatever is still unfilled
        after ``maker_attempts`` passive tries, so a leg never silently drifts
        from target if the limit never fills.

        Two opt-in adverse-selection guards bound the re-quote chase (both no-ops
        when their bps threshold is ``None``, so the PR #120 path is unchanged):
          * **chase cap** (``maker_max_chase_bps``) — clamp the passive price so
            it is never more than ``max_chase_bps`` from the *arrival* mid; in a
            fast tape the leg rests at the cap instead of chasing price away.
          * **early adverse-drift cross** (``maker_adverse_drift_bps``) — if the
            mid drifts that far *against* the order, stop re-quoting and cross the
            remainder as a taker immediately rather than waiting out the budget.

        Per-leg arrival mid, average fill price, slippage-vs-arrival, attempts and
        the cross reason are recorded to ``last_fills['legs']`` for the metrics.
        """
        symbol, side = order.symbol, order.side
        # +1 = a rising mid is adverse for a buy; -1 = a falling mid is adverse
        # for a sell. Used for both the drift trigger and the slippage sign.
        adverse_sign = 1.0 if side == "buy" else -1.0
        remaining = float(order.size)
        arrival_mid: float | None = None
        maker_notional = 0.0  # Σ price·qty over maker fills
        maker_qty = 0.0
        taker_notional = 0.0  # Σ price·qty over the taker remainder
        taker_qty = 0.0
        attempts_used = 0
        crossed_reason = "none"

        for attempt in range(self.maker_attempts):
            if remaining <= _SIZE_TOL:
                break
            quote = self.broker.best_quote(symbol)
            if not quote:
                break  # no price → straight to the market fallback
            bid, ask = quote
            mid_now = 0.5 * (bid + ask)
            if arrival_mid is None and mid_now > 0:
                arrival_mid = mid_now

            # Early adverse-drift cross: bail to the taker fallback now.
            if self.maker_adverse_drift_bps is not None and arrival_mid and arrival_mid > 0:
                drift_bps = 1e4 * adverse_sign * (mid_now - arrival_mid) / arrival_mid
                if drift_bps >= self.maker_adverse_drift_bps:
                    crossed_reason = "adverse_drift"
                    break

            # Rest as a maker on the near side: buy at the bid, sell at the ask.
            price = bid if side == "buy" else ask
            if not price or price <= 0:
                break
            # Chase cap: clamp the passive price within max_chase_bps of arrival.
            if self.maker_max_chase_bps is not None and arrival_mid and arrival_mid > 0:
                cap = self.maker_max_chase_bps / 1e4 * arrival_mid
                if side == "buy":
                    price = min(price, arrival_mid + cap)
                else:
                    price = max(price, arrival_mid - cap)
                if price <= 0:
                    break

            attempts_used = attempt + 1
            resting = self.broker.place_limit_order(symbol, side, remaining, price, post_only=True)
            if resting is None:
                # Rejected (would have crossed) or errored — wait and re-quote.
                self._sleep(self.maker_wait_seconds)
                continue
            self._sleep(self.maker_wait_seconds)
            # Cancel first, then read the authoritative fill, so a fill landing
            # between the check and the cancel is still counted (no double-trade).
            self.broker.cancel_order(symbol, resting.get("id"))
            filled = self.broker.filled_amount(symbol, resting)
            delta = min(filled, remaining) if filled > 0 else 0.0
            if delta > 0:
                self.last_fills["maker"] += delta
                maker_notional += delta * price  # passive fills land at our quote
                maker_qty += delta
            remaining = max(0.0, remaining - filled)
            log.info(
                "maker-first %s %s: attempt %d/%d filled %.4f, %.4f remaining",
                side,
                symbol,
                attempt + 1,
                self.maker_attempts,
                filled,
                remaining,
            )

        if remaining > _SIZE_TOL:
            # Cross the spread for the remainder. Derive the taker fill price from
            # the market order's own response (CCXT populates ``average``/``price``)
            # rather than an extra quote fetch, so the broker interaction is
            # byte-for-byte the PR #120 path when the guards are off.
            mkt = self.broker.place_market_order(symbol, side, round(remaining, 4))
            if mkt is None:
                log_event(
                    _OBS,
                    "order_failed",
                    level="error",
                    symbol=symbol,
                    side=side,
                    size=round(remaining, 4),
                    path="maker_first_fallback",
                )
                raise RuntimeError(f"{symbol}: maker-first market fallback failed")
            self.last_fills["taker"] += remaining
            taker_qty = remaining
            taker_price = _order_fill_price(mkt)
            if taker_price and taker_price > 0:
                taker_notional = remaining * taker_price
            if crossed_reason == "none":
                crossed_reason = "budget_exhausted"

        total_qty = maker_qty + taker_qty
        total_notional = maker_notional + taker_notional
        avg_fill_price = (
            (total_notional / total_qty) if (total_qty > 0 and total_notional > 0) else None
        )
        slippage_bps: float | None = None
        if avg_fill_price is not None and arrival_mid and arrival_mid > 0:
            slippage_bps = 1e4 * adverse_sign * (avg_fill_price - arrival_mid) / arrival_mid
        self._record_leg(
            order,
            arrival_mid=arrival_mid,
            avg_fill_price=avg_fill_price,
            slippage_vs_arrival_bps=slippage_bps,
            maker_filled=maker_qty,
            taker_filled=taker_qty,
            attempts=attempts_used,
            crossed_reason=crossed_reason,
        )
