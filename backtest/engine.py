"""
Event-driven backtester.

Features
--------
- Realistic fill model: fills on next-candle open + slippage
- ATR-based SL/TP tracked bar-by-bar
- Per-trade PnL and equity curve
- Walk-forward parameter optimisation
- Full metrics: Sharpe, Sortino, Calmar, max drawdown, win rate, profit factor
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Optional

from config.settings import (
    STRATEGY, RISK, SLIPPAGE_BPS, TAKER_FEE_BPS, MAKER_FEE_BPS, FUNDING_BPS, FUNDING_HOURS,
)
from strategy.indicators import add_indicators
from strategy.signals import generate_signals
from utils.logger import get_logger

log = get_logger("backtest")


# ── Trade record ──────────────────────────────────────────────────────────────

@dataclass
class Trade:
    symbol:      str
    side:        str       # "long" | "short"
    entry_time:  object
    entry_price: float
    exit_time:   object
    exit_price:  float
    size:        float
    sl:          float     # stop-loss level at time of exit (may be trailed above entry)
    tp:          float     # take-profit level at time of exit
    exit_reason: str       # "tp" | "sl" | "tp1" | "tp2" | "signal_exit" | "eod"
    initial_sl:  float = 0.0   # stop-loss set at entry (before any trailing)
    initial_tp:  float = 0.0   # take-profit set at entry
    fee:         float = 0.0   # total trading fee for this leg (entry share + exit)
    funding:     float = 0.0   # total funding cost attributed to this leg
    pnl:         float = 0.0   # GROSS price-based PnL (excludes fees & funding)
    pnl_pct:     float = 0.0

    def __post_init__(self):
        direction = 1 if self.side == "long" else -1
        self.pnl = direction * (self.exit_price - self.entry_price) * self.size
        self.pnl_pct = direction * (self.exit_price - self.entry_price) / self.entry_price
        # Backfill initial_sl/tp if not provided (e.g. legacy callers)
        if self.initial_sl == 0.0:
            self.initial_sl = self.sl
        if self.initial_tp == 0.0:
            self.initial_tp = self.tp

    @property
    def net_pnl(self) -> float:
        """PnL after deducting trading fees and funding costs."""
        return self.pnl - self.fee - self.funding


# ── Backtest result ───────────────────────────────────────────────────────────

@dataclass
class BacktestResult:
    trades:        list[Trade]
    equity_curve:  pd.Series
    params:        object
    symbol:        str
    bars_in_market: int = 0    # bars with an open position
    total_bars:     int = 0    # bars processed
    n_positions:    int = 0    # distinct positions opened (≤ len(trades) with partial TP)

    # Computed on demand
    def metrics(self) -> dict:
        if not self.trades:
            return {"error": "no trades"}

        # Net (fee-adjusted) per-trade return as a fraction of the leg notional.
        def _net_ret(t):
            notional = t.entry_price * t.size
            return t.net_pnl / notional if notional else 0.0

        returns = pd.Series([_net_ret(t) for t in self.trades])
        equity  = self.equity_curve
        peak    = equity.cummax()
        dd      = (equity - peak) / peak
        max_dd  = dd.min()

        # Win/loss and profit factor measured on NET pnl (after fees).
        winners = [t for t in self.trades if t.net_pnl > 0]
        losers  = [t for t in self.trades if t.net_pnl <= 0]

        gross_profit  = sum(t.net_pnl for t in winners)
        gross_loss    = abs(sum(t.net_pnl for t in losers))
        total_fees    = sum(t.fee for t in self.trades)
        total_funding = sum(t.funding for t in self.trades)

        # Annualised Sharpe using net per-trade returns (correct for low-frequency strategies)
        trade_rets = returns
        trades_per_year = len(self.trades) / max(
            (self.equity_curve.index[-1] - self.equity_curve.index[0]).days / 365, 0.01
        )
        ann_factor = np.sqrt(trades_per_year)
        sharpe = (
            (trade_rets.mean() / trade_rets.std()) * ann_factor
            if trade_rets.std() > 0 else 0
        )
        down_rets = trade_rets[trade_rets < 0]
        sortino = (
            (trade_rets.mean() / down_rets.std()) * ann_factor
            if len(down_rets) > 0 and down_rets.std() > 0 else 0
        )
        total_return = (equity.iloc[-1] - equity.iloc[0]) / equity.iloc[0]
        calmar = (total_return / abs(max_dd)) if max_dd != 0 else 0

        # Time-based (calendar) Sharpe/Sortino from the mark-to-market curve.
        # Standard convention: daily returns annualised by sqrt(365). More
        # comparable across strategies than the per-trade Sharpe above.
        daily_eq  = equity.resample("1D").last().ffill()
        daily_ret = daily_eq.pct_change().dropna()
        if len(daily_ret) > 1 and daily_ret.std() > 0:
            sharpe_daily = daily_ret.mean() / daily_ret.std() * np.sqrt(365)
            d_down = daily_ret[daily_ret < 0]
            sortino_daily = (daily_ret.mean() / d_down.std() * np.sqrt(365)
                             if len(d_down) > 1 and d_down.std() > 0 else 0.0)
        else:
            sharpe_daily = sortino_daily = 0.0

        # Activity / cost-efficiency stats
        exposure   = (self.bars_in_market / self.total_bars) if self.total_bars else 0.0
        n_pos      = self.n_positions or len(self.trades)
        avg_hold   = (self.bars_in_market / n_pos) if n_pos else 0.0
        expectancy = float(np.mean([t.net_pnl for t in self.trades]))
        total_cost = total_fees + total_funding
        cost_ratio = (total_cost / gross_profit) if gross_profit > 0 else float("inf")

        # Expectancy in R-multiples (net PnL per unit of entry-time risk) — the
        # most comparable measure of per-trade edge across symbols/price levels.
        r_mults = []
        for t in self.trades:
            risk = abs(t.entry_price - t.initial_sl) * t.size
            if risk > 0:
                r_mults.append(t.net_pnl / risk)
        avg_r = float(np.mean(r_mults)) if r_mults else 0.0

        return {
            "symbol":        self.symbol,
            "total_return":  f"{total_return:.2%}",
            "n_trades":      len(self.trades),
            "win_rate":      f"{len(winners)/len(self.trades):.1%}",
            "profit_factor": f"{gross_profit/gross_loss:.2f}" if gross_loss else "∞",
            "sharpe":        f"{sharpe:.2f}",
            "sharpe_daily":  f"{sharpe_daily:.2f}",
            "sortino":       f"{sortino:.2f}",
            "sortino_daily": f"{sortino_daily:.2f}",
            "calmar":        f"{calmar:.2f}",
            "max_drawdown":  f"{max_dd:.2%}",
            "avg_trade_pct": f"{returns.mean():.2%}",
            "expectancy":    f"{expectancy:.2f}",
            "avg_R":         f"{avg_r:.3f}",
            "exposure":      f"{exposure:.1%}",
            "avg_hold_bars": f"{avg_hold:.1f}",
            "n_positions":   n_pos,
            "total_fees":    f"{total_fees:.2f}",
            "total_funding": f"{total_funding:.2f}",
            "cost_drag":     f"{(total_fees + total_funding) / self.equity_curve.iloc[0]:.2%}",
            "cost_ratio":    f"{cost_ratio:.2f}",
            "final_equity":  f"{self.equity_curve.iloc[-1]:.2f}",
        }

    def print_metrics(self):
        m = self.metrics()
        log.info(f"\n{'='*50}")
        log.info(f"  BACKTEST RESULTS — {self.symbol}")
        log.info(f"{'='*50}")
        for k, v in m.items():
            log.info(f"  {k:<18}: {v}")
        log.info(f"{'='*50}\n")


# Re-export from indicators so existing callers work unchanged
from strategy.indicators import adaptive_sl_mult as _adaptive_sl_mult


def _is_funding_bar(ts, funding_hours) -> bool:
    """True if *ts* is a funding settlement instant. Requires minute == 0 so
    sub-hourly bars (e.g. 15m at 08:15/08:30/08:45) aren't charged multiple
    times within a single funding hour."""
    return ts.hour in funding_hours and ts.minute == 0


def _adx_scale(rp, adx_value: float | None) -> float:
    """Return the ADX-strength size multiplier (1.0 if disabled or no ADX)."""
    if adx_value is None or not getattr(rp, "adx_size_scale", False):
        return 1.0
    adx_ref  = getattr(rp, "adx_threshold_ref",  25.0)
    max_mult = getattr(rp, "adx_size_scale_max",   1.5)
    if adx_ref > 0 and adx_value > adx_ref:
        return min(max_mult, adx_value / adx_ref)
    return 1.0


# ── Core engine ───────────────────────────────────────────────────────────────

def run_backtest(
    df_raw: pd.DataFrame,
    symbol: str,
    params=None,
    risk_params=None,
    initial_equity: float = 10_000.0,
    slippage_bps: int = SLIPPAGE_BPS,
    fee_bps: float = TAKER_FEE_BPS,
    maker_bps: float = MAKER_FEE_BPS,
    funding_bps: float = FUNDING_BPS,
    post_only_entry: bool = False,
    maker_fill_prob: float = 0.70,
) -> BacktestResult:
    """
    Run a single backtest pass on *df_raw* (raw OHLCV DataFrame).
    Returns a BacktestResult with trade list and equity curve.

    fee_bps : TAKER fee (bps) — charged on entries and market exits
              (SL / signal flip / end-of-data force-close). Pass 0 to disable.
    maker_bps : MAKER fee (bps) — charged on take-profit exits (tp / tp1 / tp2),
              which are resting limit orders that fill as maker on Bybit.
    funding_bps : per-interval funding cost (bps of notional) charged at each
              funding timestamp (FUNDING_HOURS, UTC) the position is held.
              Modeled as a conservative cost on both sides. Pass 0 to disable.
    post_only_entry : if True, model entries as passive limit (post-only) orders
              resting at the bar open (mid) rather than crossing the spread. The
              entry fills at the open with NO slippage, and the entry cost becomes
              the *expected* cost of passive execution (see CostModel.
              expected_limit_bps): a maker fill with probability ``maker_fill_prob``
              blended with a taker chase on a miss. Exits are unchanged. Default
              False preserves the original taker-entry behaviour exactly.
    maker_fill_prob : probability a post-only entry rests and fills as maker within
              the bar (only used when ``post_only_entry`` is True).
    """
    p  = params      or STRATEGY
    rp = risk_params or RISK

    # 1. Enrich with indicators + signals
    df = add_indicators(df_raw, p)
    sig = generate_signals(df, p)
    df = df.join(sig[["signal", "sl_price", "tp_price"]], how="inner")

    # Guard: data shorter than the indicator warmup leaves nothing after dropna.
    # Return an empty result rather than indexing into an empty frame.
    if len(df) == 0:
        log.warning(f"{symbol}: no usable bars after indicator warmup "
                    f"({len(df_raw)} raw bars) — returning empty result")
        return BacktestResult(
            trades=[], equity_curve=pd.Series(dtype=float),
            params=p, symbol=symbol, bars_in_market=0, total_bars=0, n_positions=0,
        )

    slippage     = slippage_bps / 10_000
    fee_rate     = fee_bps / 10_000      # taker: entries + market exits
    maker_rate   = maker_bps / 10_000    # maker: resting TP limit exits
    funding_rate = funding_bps / 10_000
    funding_hours = set(FUNDING_HOURS)

    # Post-only entry: model the entry as a passive limit at the bar open (mid)
    # rather than a taker that crosses the spread. The effective entry-cost rate
    # is the *expected* cost of passive execution (maker fill w.p. maker_fill_prob,
    # taker chase on a miss) and the fill price is the clean open (no slippage).
    # Built once from the same fee assumptions so the engine and the standalone
    # studies agree. See backtest/execution.CostModel.expected_limit_bps.
    if post_only_entry:
        from backtest.execution import CostModel
        _entry_cm = CostModel(taker_bps=fee_bps, maker_bps=maker_bps,
                              slippage_bps=slippage_bps,
                              maker_fill_prob=maker_fill_prob)
        entry_cost_rate = _entry_cm.expected_limit_bps() / 10_000
        entry_slippage = 0.0   # passive: rest at mid, no spread crossed
    else:
        entry_cost_rate = fee_rate
        entry_slippage = slippage

    equity      = initial_equity   # realized (cash) equity — drives sizing & circuit breakers
    peak_equity = initial_equity
    trades: list[Trade] = []
    # Mark-to-market equity curve: realized equity + unrealised PnL of any open
    # position, sampled every bar. This captures open-position drawdown that a
    # realized-only curve (updated solely at trade closes) would hide.
    equity_curve: list[tuple] = [(df.index[0], equity)]

    position: Optional[dict] = None   # current open position
    cooldown_remaining:    int = 0    # bars until next entry is allowed
    consec_losses:         int = 0    # consecutive losing trades
    consec_pause_remaining:int = 0    # bars remaining in consecutive-loss pause
    bars_in_market:        int = 0    # bars with an open position
    n_positions:           int = 0    # distinct positions opened

    cooldown_bars      = getattr(p,  "cooldown_bars",         0)
    max_hold_bars      = getattr(p,  "max_hold_bars",         0)
    max_consec_losses  = getattr(rp, "max_consec_losses",     0)
    consec_cooldown_b  = getattr(rp, "consec_loss_cooldown",  48)

    for i in range(1, len(df)):
        row    = df.iloc[i]
        prev   = df.iloc[i - 1]
        ts     = df.index[i]

        if cooldown_remaining > 0:
            cooldown_remaining -= 1
        if consec_pause_remaining > 0:
            consec_pause_remaining -= 1

        # ── Manage open position ──────────────────────────────────────
        if position is not None:
            hi, lo  = row["high"], row["low"]
            side    = position["side"]
            atr_now = row["atr"]

            # Funding settlement: charged on notional at each funding timestamp held.
            if funding_rate > 0 and _is_funding_bar(ts, funding_hours):
                f = funding_rate * row["close"] * position["size"]
                equity -= f
                position["funding_unallocated"] += f

            # Update trailing stop before checking exits
            if p.trail_enable and not pd.isna(atr_now) and atr_now > 0:
                sl_dist = position["sl_dist"]
                if side == "long":
                    position["best_price"] = max(position["best_price"], hi)
                    if not position["be_triggered"]:
                        if position["best_price"] >= position["entry"] + p.trail_be_r * sl_dist:
                            position["sl"] = max(position["sl"], position["entry"])
                            position["be_triggered"] = True
                    if position["be_triggered"]:
                        trail_sl = position["best_price"] - p.trail_atr_mult * atr_now
                        if trail_sl > position["sl"]:
                            position["sl"] = trail_sl
                else:  # short
                    position["best_price"] = min(position["best_price"], lo)
                    if not position["be_triggered"]:
                        if position["best_price"] <= position["entry"] - p.trail_be_r * sl_dist:
                            position["sl"] = min(position["sl"], position["entry"])
                            position["be_triggered"] = True
                    if position["be_triggered"]:
                        trail_sl = position["best_price"] + p.trail_atr_mult * atr_now
                        if trail_sl < position["sl"]:
                            position["sl"] = trail_sl

            # ── Partial TP1 (first half exit) ─────────────────────────
            if (not position["tp1_hit"] and position["tp1"] is not None):
                tp1_p    = position["tp1"]
                tp1_size = position["size"] * getattr(p, "partial_tp1_pct", 0.5)
                tp1_hit  = (side == "long" and hi >= tp1_p) or \
                           (side == "short" and lo <= tp1_p)
                if tp1_hit:
                    fill = tp1_p * (1 - slippage if side == "long" else 1 + slippage)
                    direction = 1 if side == "long" else -1
                    pnl1 = direction * (fill - position["entry"]) * tp1_size
                    # Fee: exit fee on this leg + the entry-fee share for this size
                    exit_fee1  = fill * tp1_size * maker_rate   # TP1 = resting limit (maker)
                    entry_fee1 = position["entry_fee"] * (tp1_size / position["entry_size"])
                    position["entry_fee_unallocated"] -= entry_fee1
                    leg_fee = exit_fee1 + entry_fee1
                    # Funding share for the closed fraction (funding already charged to equity)
                    leg_funding = position["funding_unallocated"] * (tp1_size / position["size"])
                    position["funding_unallocated"] -= leg_funding
                    equity += pnl1 - exit_fee1
                    peak_equity = max(peak_equity, equity)

                    trades.append(Trade(
                        symbol      = symbol,
                        side        = side,
                        entry_time  = position["entry_time"],
                        entry_price = position["entry"],
                        exit_time   = ts,
                        exit_price  = fill,
                        size        = tp1_size,
                        sl          = position["sl"],
                        tp          = tp1_p,
                        exit_reason = "tp1",
                        initial_sl  = position["initial_sl"],
                        initial_tp  = position["initial_tp"],
                        fee         = leg_fee,
                        funding     = leg_funding,
                    ))
                    # Reduce size; trail the remainder from TP1 level
                    position["size"]        -= tp1_size
                    position["sl"]           = position["entry"]   # floor at breakeven
                    position["tp"]           = position["tp2"] if position["tp2"] else position["tp"]
                    position["tp1_hit"]      = True
                    # Engage trailing immediately from TP1 so SL = TP1 - trail_atr
                    # rather than sitting at entry, which almost never allows TP2 to be hit
                    position["be_triggered"] = True
                    position["best_price"]   = fill  # best_price = TP1 fill price

            # ── Full exit: SL / TP / signal flip ──────────────────────
            # After TP1 is already closed (tp1_hit), the remainder has a
            # fixed TP2 target and a trailing SL. Check TP2 first — it
            # represents a resting limit order that fills on the way up,
            # before any subsequent intrabar pullback to the trailing SL.
            exit_price  = None
            exit_reason = None

            if side == "long":
                tp_val = position["tp"]
                if position["tp1_hit"] and hi >= tp_val:
                    exit_price  = tp_val * (1 - slippage)
                    exit_reason = "tp2"
                elif lo <= position["sl"]:
                    exit_price  = position["sl"] * (1 - slippage)
                    exit_reason = "sl"
                elif not position["tp1_hit"] and hi >= tp_val:
                    exit_price  = tp_val * (1 - slippage)
                    exit_reason = "tp"
                elif prev["signal"] == -1:
                    exit_price  = row["open"] * (1 - slippage)
                    exit_reason = "signal_exit"
            else:  # short
                tp_val = position["tp"]
                if position["tp1_hit"] and lo <= tp_val:
                    exit_price  = tp_val * (1 + slippage)
                    exit_reason = "tp2"
                elif hi >= position["sl"]:
                    exit_price  = position["sl"] * (1 + slippage)
                    exit_reason = "sl"
                elif not position["tp1_hit"] and lo <= tp_val:
                    exit_price  = tp_val * (1 + slippage)
                    exit_reason = "tp"
                elif prev["signal"] == 1:
                    exit_price  = row["open"] * (1 + slippage)
                    exit_reason = "signal_exit"

            # Max-hold time stop (lowest priority — only if nothing else exited)
            if (exit_price is None and max_hold_bars > 0
                    and (i - position["entry_bar"]) >= max_hold_bars):
                exit_price  = row["close"] * (1 - slippage if side == "long" else 1 + slippage)
                exit_reason = "time_exit"

            if exit_price is not None:
                direction = 1 if side == "long" else -1
                pnl = direction * (exit_price - position["entry"]) * position["size"]
                # Fee: exit fee on remaining size + any unallocated entry-fee share
                # TP exits fill as maker (resting limit); SL / signal flip are market (taker)
                exit_rate = maker_rate if exit_reason in ("tp", "tp1", "tp2") else fee_rate
                exit_fee  = exit_price * position["size"] * exit_rate
                entry_fee_share = position["entry_fee_unallocated"]
                leg_fee = exit_fee + entry_fee_share
                leg_funding = position["funding_unallocated"]   # remainder
                equity += pnl - exit_fee
                peak_equity = max(peak_equity, equity)

                trades.append(Trade(
                    symbol      = symbol,
                    side        = side,
                    entry_time  = position["entry_time"],
                    entry_price = position["entry"],
                    exit_time   = ts,
                    exit_price  = exit_price,
                    size        = position["size"],
                    sl          = position["sl"],
                    tp          = position["tp"],
                    exit_reason = exit_reason,
                    initial_sl  = position["initial_sl"],
                    initial_tp  = position["initial_tp"],
                    fee         = leg_fee,
                    funding     = leg_funding,
                ))
                position = None
                cooldown_remaining = cooldown_bars
                # Track consecutive losses (net of costs); trigger timed pause at limit
                if pnl - leg_fee - leg_funding > 0:
                    consec_losses = 0
                else:
                    consec_losses += 1
                    if max_consec_losses > 0 and consec_losses >= max_consec_losses:
                        consec_pause_remaining = consec_cooldown_b
                        consec_losses = 0   # reset counter after triggering pause

        # ── Check for new entry (only if flat, cooldowns expired) ────
        if position is None and cooldown_remaining == 0 and consec_pause_remaining == 0:
            sig_val = prev["signal"]      # signal fires on prev close
            if sig_val != 0:
                side = "long" if sig_val == 1 else "short"

                # Fill on current open. A taker entry crosses the spread
                # (entry_slippage = slippage); a post-only entry rests at mid
                # (entry_slippage = 0). Either way SL/TP re-anchor to the fill.
                entry = row["open"] * (1 + entry_slippage if side == "long" else 1 - entry_slippage)
                # Re-anchor SL/TP to actual fill price so distances are exact
                atr_val = prev["atr"]
                if pd.isna(atr_val) or atr_val == 0:
                    continue

                # Adaptive SL multiplier based on current vol regime
                vol_rank  = prev.get("atr_pct_rank", float("nan"))
                sl_mult   = _adaptive_sl_mult(vol_rank, p)  # (vol_rank, params)
                # TP maintains the same R:R as the default atr_tp_mult / atr_sl_mult
                tp_mult   = sl_mult * (p.atr_tp_mult / p.atr_sl_mult)

                sl = entry - sl_mult * atr_val if side == "long" else entry + sl_mult * atr_val
                tp = entry + tp_mult * atr_val if side == "long" else entry - tp_mult * atr_val
                stop_dist = sl_mult * atr_val
                reward    = tp_mult * atr_val

                # Risk checks (RRR is exact by construction; still validate)
                if stop_dist == 0:
                    continue
                if reward / stop_dist < rp.min_rrr - 0.01:
                    continue

                # Drawdown circuit-breaker
                dd = (peak_equity - equity) / peak_equity
                if dd > rp.max_total_dd:
                    continue

                # (consecutive-loss pause handled via consec_pause_remaining check above)

                adx_val    = prev.get("adx", float("nan"))
                adx_scale  = _adx_scale(rp, None if pd.isna(adx_val) else adx_val)
                risk_amount = equity * rp.risk_per_trade * adx_scale
                size = risk_amount / stop_dist

                # Partial TP levels
                use_partial = getattr(p, "partial_tp_enable", False)
                if use_partial:
                    tp1_dist = getattr(p, "partial_tp1_r", 1.5) * stop_dist
                    tp2_dist = getattr(p, "partial_tp2_r", 3.0) * stop_dist
                    tp1 = entry + tp1_dist if side == "long" else entry - tp1_dist
                    tp2 = entry + tp2_dist if side == "long" else entry - tp2_dist
                else:
                    tp1, tp2 = None, None

                # Entry fee on full notional, charged immediately. With post-only
                # entry this is the *expected* passive-execution cost (maker fill
                # blended with a taker chase on a miss); otherwise the taker fee.
                entry_fee = entry * size * entry_cost_rate
                equity -= entry_fee
                n_positions += 1

                position = {
                    "side":         side,
                    "entry":        entry,
                    "sl":           sl,
                    "tp":           tp,
                    "initial_sl":   sl,    # entry-time SL — never changes
                    "initial_tp":   tp,    # entry-time TP — never changes
                    "tp1":          tp1,
                    "tp2":          tp2,
                    "tp1_hit":      False,
                    "size":         size,
                    "entry_size":   size,         # original size (for entry-fee allocation)
                    "entry_fee":    entry_fee,    # total entry fee (allocated across exit legs)
                    "entry_fee_unallocated": entry_fee,  # remaining to attribute
                    "funding_unallocated": 0.0,  # funding paid but not yet attributed to a leg
                    "entry_time":   ts,
                    "entry_bar":    i,
                    "sl_dist":      stop_dist,
                    "best_price":   entry,
                    "be_triggered": False,
                }

        # ── Mark-to-market: sample equity (incl. unrealised PnL) every bar ──
        if position is not None:
            direction = 1 if position["side"] == "long" else -1
            unrealised = direction * (row["close"] - position["entry"]) * position["size"]
            bars_in_market += 1
        else:
            unrealised = 0.0
        equity_curve.append((ts, equity + unrealised))

    # Force-close any open position at last bar
    if position is not None:
        last_row   = df.iloc[-1]
        last_ts    = df.index[-1]
        exit_price = last_row["close"]
        direction  = 1 if position["side"] == "long" else -1
        pnl = direction * (exit_price - position["entry"]) * position["size"]
        exit_fee = exit_price * position["size"] * fee_rate
        leg_fee  = exit_fee + position.get("entry_fee_unallocated", 0.0)
        leg_funding = position.get("funding_unallocated", 0.0)
        equity += pnl - exit_fee
        trades.append(Trade(
            symbol      = symbol,
            side        = position["side"],
            entry_time  = position["entry_time"],
            entry_price = position["entry"],
            exit_time   = last_ts,
            exit_price  = exit_price,
            size        = position["size"],
            sl          = position["sl"],
            tp          = position["tp"],
            exit_reason = "eod",
            initial_sl  = position.get("initial_sl", position["sl"]),
            initial_tp  = position.get("initial_tp", position["tp"]),
            fee         = leg_fee,
            funding     = leg_funding,
        ))
        equity_curve.append((last_ts, equity))

    # Build equity curve Series
    eq_idx = [e[0] for e in equity_curve]
    eq_val = [e[1] for e in equity_curve]
    equity_series = pd.Series(eq_val, index=eq_idx, name="equity")

    return BacktestResult(
        trades         = trades,
        equity_curve   = equity_series,
        params         = p,
        symbol         = symbol,
        bars_in_market = bars_in_market,
        total_bars     = len(df) - 1,
        n_positions    = n_positions,
    )
