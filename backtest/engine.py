"""
Event-driven backtester.

AUTHORITATIVE ENGINE. This is the validated backtester: every backtest number
the dashboard displays comes from ``run_backtest`` here. The ``core/`` package
contains a separate legacy spot engine that is NOT used for any displayed
numbers — see ``ENGINE_PARITY.md`` and ``tests/test_engine_parity.py``.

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
from dataclasses import dataclass
from typing import Optional

from config.settings import (
    STRATEGY,
    RISK,
    SLIPPAGE_BPS,
    TAKER_FEE_BPS,
    MAKER_FEE_BPS,
    FUNDING_BPS,
    FUNDING_HOURS,
)
from backtest.execution import CostModel
from strategy.indicators import add_indicators
from strategy.signals import generate_signals
from risk.manager import RiskManager, historical_var
from utils.logger import get_logger

log = get_logger("backtest")

# Daily returns are annualised with sqrt(365) — crypto trades 365 days/yr.
# Hoisted to one named constant so the convention is defined and documented
# once (used by both run_backtest metrics and run_portfolio_backtest).
_ANN_SQRT_DAYS = np.sqrt(365)


# ── Trade record ──────────────────────────────────────────────────────────────


@dataclass
class Trade:
    """A single closed trade leg with its costs and realism annotations.

    One opened position can produce multiple ``Trade`` records when partial
    take-profit splits it (e.g. a ``tp1`` leg and a ``tp2``/``sl`` leg). ``pnl``
    is gross price-based PnL; fees and funding are tracked separately and netted
    by the :pyattr:`net_pnl` property. The realism fields default to inert and
    are only populated when a RealismParams model is in effect.
    """

    symbol: str
    side: str  # "long" | "short"
    entry_time: object
    entry_price: float
    exit_time: object
    exit_price: float
    size: float
    sl: float  # stop-loss level at time of exit (may be trailed above entry)
    tp: float  # take-profit level at time of exit
    exit_reason: str  # "tp" | "sl" | "tp1" | "tp2" | "signal_exit" | "eod"
    initial_sl: float = 0.0  # stop-loss set at entry (before any trailing)
    initial_tp: float = 0.0  # take-profit set at entry
    fee: float = 0.0  # total trading fee for this leg (entry share + exit)
    funding: float = 0.0  # total funding cost attributed to this leg
    pnl: float = 0.0  # GROSS price-based PnL (excludes fees & funding)
    pnl_pct: float = 0.0
    # ── Realism annotations (default-inert; populated only by RealismParams) ──
    gap_risk: bool = False  # exit filled through an overnight gap (> threshold)
    liquidated: bool = False  # closed at the maintenance-margin liquidation price
    impact_cost: float = 0.0  # $ lost to volume-proportional market impact (entry+exit)
    requested_size: float = 0.0  # size requested at entry (> size if only partially filled)
    fill_bars: int = 1  # number of bars the entry was spread across

    def __post_init__(self):
        direction = 1 if self.side == "long" else -1
        self.pnl = direction * (self.exit_price - self.entry_price) * self.size
        self.pnl_pct = direction * (self.exit_price - self.entry_price) / self.entry_price
        # Backfill initial_sl/tp if not provided (e.g. legacy callers)
        if self.initial_sl == 0.0:
            self.initial_sl = self.sl
        if self.initial_tp == 0.0:
            self.initial_tp = self.tp
        if self.requested_size == 0.0:
            self.requested_size = self.size

    @property
    def net_pnl(self) -> float:
        """PnL after deducting trading fees and funding costs."""
        return self.pnl - self.fee - self.funding


# ── Backtest result ───────────────────────────────────────────────────────────


@dataclass
class BacktestResult:
    """Result of a single backtest pass: the trade list, equity curve, and the
    params/symbol that produced them. Metrics are computed on demand by
    :pymeth:`metrics`."""

    trades: list[Trade]
    equity_curve: pd.Series
    params: object
    symbol: str
    bars_in_market: int = 0  # bars with an open position
    total_bars: int = 0  # bars processed
    n_positions: int = 0  # distinct positions opened (≤ len(trades) with partial TP)

    # Computed on demand
    def metrics(self) -> dict:
        """Compute the full performance metrics dict for this result.

        Returns a dict of formatted strings/numbers covering return, trade
        count, win rate, profit factor, per-trade and calendar-daily Sharpe /
        Sortino, Calmar, max drawdown, expectancy, average R-multiple, exposure,
        fees, funding, and cost ratios. All win/loss and profit-factor figures
        are net of fees and funding. Prefer ``sharpe_daily`` over ``sharpe`` (see
        the project README on why per-trade Sharpe overstates at low exposure).

        Returns:
            dict: Metrics, or ``{"error": "no trades"}`` if no trades were taken.
        """
        if not self.trades:
            return {"error": "no trades"}

        # Net (fee-adjusted) per-trade return as a fraction of the leg notional.
        def _net_ret(t):
            notional = t.entry_price * t.size
            return t.net_pnl / notional if notional else 0.0

        returns = pd.Series([_net_ret(t) for t in self.trades])
        equity = self.equity_curve
        peak = equity.cummax()
        dd = (equity - peak) / peak
        max_dd = dd.min()

        # Win/loss and profit factor measured on NET pnl (after fees).
        winners = [t for t in self.trades if t.net_pnl > 0]
        losers = [t for t in self.trades if t.net_pnl <= 0]

        gross_profit = sum(t.net_pnl for t in winners)
        gross_loss = abs(sum(t.net_pnl for t in losers))
        total_fees = sum(t.fee for t in self.trades)
        total_funding = sum(t.funding for t in self.trades)

        # Annualised Sharpe using net per-trade returns (correct for low-frequency strategies)
        trade_rets = returns
        trades_per_year = len(self.trades) / max(
            (self.equity_curve.index[-1] - self.equity_curve.index[0]).days / 365, 0.01
        )
        ann_factor = np.sqrt(trades_per_year)
        sharpe = (trade_rets.mean() / trade_rets.std()) * ann_factor if trade_rets.std() > 0 else 0
        down_rets = trade_rets[trade_rets < 0]
        sortino = (
            (trade_rets.mean() / down_rets.std()) * ann_factor
            if len(down_rets) > 0 and down_rets.std() > 0
            else 0
        )
        total_return = (equity.iloc[-1] - equity.iloc[0]) / equity.iloc[0]
        calmar = (total_return / abs(max_dd)) if max_dd != 0 else 0

        # Time-based (calendar) Sharpe/Sortino from the mark-to-market curve.
        # Standard convention: daily returns annualised by sqrt(365). More
        # comparable across strategies than the per-trade Sharpe above.
        daily_eq = equity.resample("1D").last().ffill()
        daily_ret = daily_eq.pct_change().dropna()
        if len(daily_ret) > 1 and daily_ret.std() > 0:
            sharpe_daily = daily_ret.mean() / daily_ret.std() * _ANN_SQRT_DAYS
            d_down = daily_ret[daily_ret < 0]
            sortino_daily = (
                daily_ret.mean() / d_down.std() * _ANN_SQRT_DAYS
                if len(d_down) > 1 and d_down.std() > 0
                else 0.0
            )
        else:
            sharpe_daily = sortino_daily = 0.0

        # Activity / cost-efficiency stats
        exposure = (self.bars_in_market / self.total_bars) if self.total_bars else 0.0
        n_pos = self.n_positions or len(self.trades)
        avg_hold = (self.bars_in_market / n_pos) if n_pos else 0.0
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
            "symbol": self.symbol,
            "total_return": f"{total_return:.2%}",
            "n_trades": len(self.trades),
            "win_rate": f"{len(winners)/len(self.trades):.1%}",
            "profit_factor": f"{gross_profit/gross_loss:.2f}" if gross_loss else "∞",
            "sharpe": f"{sharpe:.2f}",
            "sharpe_daily": f"{sharpe_daily:.2f}",
            "sortino": f"{sortino:.2f}",
            "sortino_daily": f"{sortino_daily:.2f}",
            "calmar": f"{calmar:.2f}",
            "max_drawdown": f"{max_dd:.2%}",
            "avg_trade_pct": f"{returns.mean():.2%}",
            "expectancy": f"{expectancy:.2f}",
            "avg_R": f"{avg_r:.3f}",
            "exposure": f"{exposure:.1%}",
            "avg_hold_bars": f"{avg_hold:.1f}",
            "n_positions": n_pos,
            "total_fees": f"{total_fees:.2f}",
            "total_funding": f"{total_funding:.2f}",
            "cost_drag": f"{(total_fees + total_funding) / self.equity_curve.iloc[0]:.2%}",
            "cost_ratio": f"{cost_ratio:.2f}",
            "final_equity": f"{self.equity_curve.iloc[-1]:.2f}",
        }

    def print_metrics(self):
        """Pretty-print the :pymeth:`metrics` dict to the logger as a banner."""
        m = self.metrics()
        log.info(f"\n{'='*50}")
        log.info(f"  BACKTEST RESULTS — {self.symbol}")
        log.info(f"{'='*50}")
        for k, v in m.items():
            log.info(f"  {k:<18}: {v}")
        log.info(f"{'='*50}\n")


# ── Execution-realism parameters ────────────────────────────────────────────


@dataclass
class RealismParams:
    """
    Toggles and coefficients for the execution-realism layer. Every feature is
    OFF by default, so a backtest run without a RealismParams (or with the
    default one) reproduces the legacy idealised fills exactly.

    Market impact
        impact_frac = impact_coef * participation**impact_exponent, where
        participation = order_size / bar_volume (both in base units, capped at
        1.0). A square-root law (exponent 0.5) is the standard microstructure
        model. With impact_coef=0.1 a trade equal to the entire bar volume
        (100% participation) pays 10% — extreme by construction; realistic
        sub-1%-participation trades pay well under 1%. Applied as an adverse
        shift to MARKET (taker) fills only — entries and SL/signal/eod/liq
        exits. Resting-limit TP exits fill as maker and pay no impact.

    Partial fills
        A single bar can absorb at most max_vol_fraction * bar_volume of the
        target size. The unfilled remainder is carried to the next bar (VWAP
        entry) for up to max_fill_bars bars, after which it is cancelled.

    Gap risk
        A close→open move larger than gap_threshold is a gap. When a stop or
        liquidation level is gapped through, the fill happens at the (worse)
        open price rather than at the level, and the trade is flagged gap_risk.

    Liquidation
        A leveraged position is force-closed at its maintenance-margin
        liquidation price if the bar trades through it before the stop. At
        leverage 1.0 the liquidation price is effectively unreachable.
    """

    # Market impact
    market_impact: bool = False
    impact_coef: float = 0.1
    impact_exponent: float = 0.5
    # Partial fills
    partial_fills: bool = False
    max_vol_fraction: float = 0.10
    max_fill_bars: int = 5
    # Overnight gap risk
    gap_detection: bool = False
    gap_threshold: float = 0.02
    # Liquidation
    liquidation: bool = False
    leverage: float = 1.0
    maint_margin_rate: float = 0.005


def _impact_fraction(size: float, volume: float, rp: RealismParams) -> float:
    """Fractional adverse price move from market impact for an order of `size`
    base units on a bar of `volume` base units. Returns 0.0 when impact is
    disabled. A zero-volume bar is treated as 100% participation (worst case)."""
    if not rp.market_impact or size <= 0:
        return 0.0
    participation = 1.0 if volume <= 0 else min(size / volume, 1.0)
    return rp.impact_coef * (participation**rp.impact_exponent)


def _liquidation_price(side: str, entry: float, leverage: float, maint_margin_rate: float) -> float:
    """Isolated-margin liquidation price for a linear perp (fees ignored).

    long : entry * (1 - 1/leverage + mmr)   short : entry * (1 + 1/leverage - mmr)
    """
    if leverage <= 0:
        return 0.0 if side == "long" else float("inf")
    if side == "long":
        return entry * (1.0 - 1.0 / leverage + maint_margin_rate)
    return entry * (1.0 + 1.0 / leverage - maint_margin_rate)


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
    adx_ref = getattr(rp, "adx_threshold_ref", 25.0)
    max_mult = getattr(rp, "adx_size_scale_max", 1.5)
    if adx_ref > 0 and adx_value > adx_ref:
        return min(max_mult, adx_value / adx_ref)
    return 1.0


# ── Dynamic-risk overlay columns ────────────────────────────────────────────


def _pct_rank_last(w: np.ndarray) -> float:
    """Percentile rank of the last (current) value within window ``w`` —
    fraction of valid observations ≤ current. NaN-robust; causal."""
    cur = w[-1]
    valid = w[~np.isnan(w)]
    if cur != cur or valid.size < 2:  # NaN current / too little data
        return np.nan
    return float((valid <= cur).sum()) / valid.size


def _add_risk_overlays(df: pd.DataFrame, rp) -> pd.DataFrame:
    """Attach causal ``rvol_rank`` (realized-vol percentile) and ``var1d``
    (1-day historical-sim VaR) columns used by the dynamic-risk overlays.

    Both are leak-free (use only information up to each bar) and filled with
    neutral values (rank 0.5, VaR 0.0) so they never drop rows. The columns
    are always computed but only *read* when the matching overlay flag is on,
    so an overlays-off run is identical to the pre-overlay engine.
    """
    df = df.copy()
    win_v = getattr(rp, "vol_regime_window", 20)
    hist_v = getattr(rp, "vol_regime_hist", 252)
    ret = df["close"].pct_change()
    rvol = ret.rolling(win_v).std()
    df["rvol_rank"] = rvol.rolling(hist_v).apply(_pct_rank_last, raw=True).fillna(0.5)
    conf = getattr(rp, "var_confidence", 0.95)
    win = getattr(rp, "var_window", 252)
    if isinstance(df.index, pd.DatetimeIndex):
        daily = df["close"].resample("1D").last()
        dret = daily.pct_change()
        var_daily = dret.rolling(win).apply(lambda w: historical_var(w, conf), raw=True)
        df["var1d"] = var_daily.reindex(df.index, method="ffill").fillna(0.0)
    else:  # no datetime index → 24-bar "day" proxy
        dret = df["close"].pct_change(24)
        df["var1d"] = (
            dret.rolling(win * 24).apply(lambda w: historical_var(w, conf), raw=True).fillna(0.0)
        )
    return df


# ── Core engine ───────────────────────────────────────────────────────────────


class _RowView:
    """O(1) read-only view of a single bar, backed by per-column numpy arrays.

    Replaces ``df.iloc[i]`` inside the hot loop: building a pandas Series per
    bar (47k+ times) dominated the backtest runtime via dtype inference and
    index boxing (``fast_xs`` / ``find_common_type`` / ``datetimelike.__getitem__``).
    Indexing pre-extracted arrays is ~40x cheaper and, because each column keeps
    its own dtype, more numerically faithful than ``iloc``'s row-wise upcast.

    Supports the exact ``row[key]`` / ``row.get(key, default)`` call sites the
    loop already uses, so behaviour is identical."""

    __slots__ = ("_cols", "_i")

    def __init__(self, cols: dict, i: int):
        self._cols = cols
        self._i = i

    def __getitem__(self, key):
        return self._cols[key][self._i]

    def get(self, key, default=None):
        arr = self._cols.get(key)
        return default if arr is None else arr[self._i]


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
    realism: "RealismParams | None" = None,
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
    p = params or STRATEGY
    rp = risk_params or RISK
    rlm = realism or RealismParams()

    # 1. Enrich with indicators + signals
    df = add_indicators(df_raw, p)
    sig = generate_signals(df, p)
    df = df.join(sig[["signal", "sl_price", "tp_price"]], how="inner")

    # Guard: data shorter than the indicator warmup leaves nothing after dropna.
    # Return an empty result rather than indexing into an empty frame.
    if len(df) == 0:
        log.warning(
            f"{symbol}: no usable bars after indicator warmup "
            f"({len(df_raw)} raw bars) — returning empty result"
        )
        return BacktestResult(
            trades=[],
            equity_curve=pd.Series(dtype=float),
            params=p,
            symbol=symbol,
            bars_in_market=0,
            total_bars=0,
            n_positions=0,
        )

    # Dynamic-risk overlay columns (leak-free; only read when flags on)
    df = _add_risk_overlays(df, rp)

    slippage = slippage_bps / 10_000
    fee_rate = fee_bps / 10_000  # taker: entries + market exits
    maker_rate = maker_bps / 10_000  # maker: resting TP limit exits
    funding_rate = funding_bps / 10_000
    funding_hours = set(FUNDING_HOURS)

    # Entry cost rate: for post-only entries, use the expected passive-execution
    # cost (maker fill blended with taker chase on a miss); otherwise taker.
    if post_only_entry:
        _entry_cm = CostModel(
            taker_bps=fee_bps,
            maker_bps=maker_bps,
            slippage_bps=slippage_bps,
            maker_fill_prob=maker_fill_prob,
        )
        entry_cost_rate = _entry_cm.expected_limit_bps() / 10_000
        entry_slippage = 0.0  # passive entry rests at mid — no spread crossed
    else:
        entry_cost_rate = fee_rate
        entry_slippage = slippage

    equity = initial_equity  # realized (cash) equity — drives sizing & circuit breakers
    peak_equity = initial_equity
    # RiskManager drives the dynamic-risk overlays (VaR cap, drawdown de-risk,
    # vol-regime sizing). Its state is updated at the END of each bar and read
    # on the NEXT bar, so every overlay decision is leak-free. With all overlay
    # flags off, every multiplier is 1.0 and behaviour is identical to before.
    rm = RiskManager(params=rp, equity=initial_equity)
    trades: list[Trade] = []
    # Mark-to-market equity curve: realized equity + unrealised PnL of any open
    # position, sampled every bar. This captures open-position drawdown that a
    # realized-only curve (updated solely at trade closes) would hide.
    equity_curve: list[tuple] = [(df.index[0], equity)]

    position: Optional[dict] = None  # current open position
    cooldown_remaining: int = 0  # bars until next entry is allowed
    consec_losses: int = 0  # consecutive losing trades
    consec_pause_remaining: int = 0  # bars remaining in consecutive-loss pause
    bars_in_market: int = 0  # bars with an open position
    n_positions: int = 0  # distinct positions opened

    cooldown_bars = getattr(p, "cooldown_bars", 0)
    max_hold_bars = getattr(p, "max_hold_bars", 0)
    max_consec_losses = getattr(rp, "max_consec_losses", 0)
    consec_cooldown_b = getattr(rp, "consec_loss_cooldown", 48)

    # Pre-extract every column to a numpy array once, and the index to a list of
    # Timestamps, so the hot loop indexes arrays (O(1)) instead of building a
    # pandas Series per bar (see _RowView).
    _cols = {c: df[c].to_numpy() for c in df.columns}
    _ts = df.index.to_list()

    for i in range(1, len(df)):
        row = _RowView(_cols, i)
        prev = _RowView(_cols, i - 1)
        ts = _ts[i]

        if cooldown_remaining > 0:
            cooldown_remaining -= 1
        if consec_pause_remaining > 0:
            consec_pause_remaining -= 1

        # ── Manage open position ──────────────────────────────────────
        if position is not None:
            hi, lo = row["high"], row["low"]
            side = position["side"]
            atr_now = row["atr"]
            sl_before_bar = position["sl"]
            original_sl_hit = (side == "long" and lo <= sl_before_bar) or (
                side == "short" and hi >= sl_before_bar
            )

            # ── Partial-fill continuation: absorb more of a carried order ──
            # A bar can fill at most max_vol_fraction * bar_volume of the target.
            # The remainder is carried (VWAP entry) until filled or max_fill_bars
            # bars elapse, after which the unfilled balance is cancelled.
            if (
                rlm.partial_fills
                and position["pending_size"] > 0
                and position["fill_bars_remaining"] > 0
            ):
                cap = rlm.max_vol_fraction * row["volume"]
                chunk = min(position["pending_size"], cap) if cap > 0 else 0.0
                if chunk > 0:
                    base = row["open"] * (1 + slippage if side == "long" else 1 - slippage)
                    imp = _impact_fraction(chunk, row["volume"], rlm)
                    fill = base * (1 + imp if side == "long" else 1 - imp)
                    new_size = position["size"] + chunk
                    position["entry"] = (
                        position["entry"] * position["size"] + fill * chunk
                    ) / new_size
                    position["size"] = new_size
                    position["entry_size"] = new_size
                    chunk_fee = fill * chunk * fee_rate
                    equity -= chunk_fee
                    position["entry_fee"] += chunk_fee
                    position["entry_fee_unallocated"] += chunk_fee
                    position["impact_unallocated"] += base * imp * chunk
                    position["pending_size"] -= chunk
                    position["fill_bars"] += 1
                position["fill_bars_remaining"] -= 1
                if position["fill_bars_remaining"] <= 0:
                    position["pending_size"] = 0.0  # cancel unfilled remainder

            # Funding settlement: charged on notional at each funding timestamp held.
            if funding_rate > 0 and _is_funding_bar(ts, funding_hours):
                f = funding_rate * row["close"] * position["size"]
                equity -= f
                position["funding_unallocated"] += f

            # Update trailing stop before checking exits
            if not original_sl_hit and p.trail_enable and not pd.isna(atr_now) and atr_now > 0:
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

            # OHLC bars do not reveal intrabar path. If both a stop and a target
            # are touched, assume the adverse stop happened first.
            sl_hit = (side == "long" and lo <= position["sl"]) or (
                side == "short" and hi >= position["sl"]
            )

            # ── Partial TP1 (first half exit) ─────────────────────────
            if not sl_hit and not position["tp1_hit"] and position["tp1"] is not None:
                tp1_p = position["tp1"]
                tp1_size = position["size"] * getattr(p, "partial_tp1_pct", 0.5)
                tp1_hit = (side == "long" and hi >= tp1_p) or (side == "short" and lo <= tp1_p)
                if tp1_hit:
                    fill = tp1_p * (1 - slippage if side == "long" else 1 + slippage)
                    direction = 1 if side == "long" else -1
                    pnl1 = direction * (fill - position["entry"]) * tp1_size
                    # Fee: exit fee on this leg + the entry-fee share for this size
                    exit_fee1 = fill * tp1_size * maker_rate  # TP1 = resting limit (maker)
                    entry_fee1 = position["entry_fee"] * (tp1_size / position["entry_size"])
                    position["entry_fee_unallocated"] -= entry_fee1
                    leg_fee = exit_fee1 + entry_fee1
                    # Funding share for the closed fraction (funding already charged to equity)
                    leg_funding = position["funding_unallocated"] * (tp1_size / position["size"])
                    position["funding_unallocated"] -= leg_funding
                    # Entry-side impact share for the closed fraction (TP1 is a
                    # resting-limit maker fill → no exit impact of its own).
                    leg_impact = position["impact_unallocated"] * (tp1_size / position["size"])
                    position["impact_unallocated"] -= leg_impact
                    equity += pnl1 - exit_fee1
                    peak_equity = max(peak_equity, equity)

                    trades.append(
                        Trade(
                            symbol=symbol,
                            side=side,
                            entry_time=position["entry_time"],
                            entry_price=position["entry"],
                            exit_time=ts,
                            exit_price=fill,
                            size=tp1_size,
                            sl=position["sl"],
                            tp=tp1_p,
                            exit_reason="tp1",
                            initial_sl=position["initial_sl"],
                            initial_tp=position["initial_tp"],
                            fee=leg_fee,
                            funding=leg_funding,
                            impact_cost=leg_impact,
                            requested_size=position["requested_size"],
                            fill_bars=position["fill_bars"],
                        )
                    )
                    # Reduce size; trail the remainder from TP1 level
                    position["size"] -= tp1_size
                    position["sl"] = position["entry"]  # floor at breakeven
                    position["tp"] = position["tp2"] if position["tp2"] else position["tp"]
                    position["tp1_hit"] = True
                    # Engage trailing immediately from TP1 so SL = TP1 - trail_atr
                    # rather than sitting at entry, which almost never allows TP2 to be hit
                    position["be_triggered"] = True
                    position["best_price"] = fill  # best_price = TP1 fill price

            # ── Full exit: SL / TP / signal flip ──────────────────────
            # After TP1 is already closed (tp1_hit), the remainder has a fixed
            # TP2 target and a trailing SL. OHLC bars do not reveal path, so a
            # same-bar SL/TP2 collision is resolved conservatively as an SL.
            exit_price = None
            exit_reason = None
            gap_fill = False  # this exit filled through a gapped open
            liq_fill = False  # this exit was a forced liquidation

            # Overnight gap: prior close → this bar's open
            prev_close = prev["close"]
            gap_open = row["open"]
            gap_pct = (gap_open - prev_close) / prev_close if prev_close else 0.0
            is_gap = rlm.gap_detection and abs(gap_pct) > rlm.gap_threshold

            # Maintenance-margin liquidation price for the (averaged/trailed) entry
            liq_price = (
                _liquidation_price(side, position["entry"], rlm.leverage, rlm.maint_margin_rate)
                if rlm.liquidation
                else None
            )

            if side == "long":
                tp_val = position["tp"]
                # Liquidation preempts the stop only when it sits closer to entry
                # (high leverage); otherwise the stop is reached first. Downside
                # levels (liquidation, SL) are resolved before upside TP2/TP on the
                # same bar — OHLC bars do not reveal path, so exits stay conservative.
                if liq_price is not None and lo <= liq_price and liq_price >= position["sl"]:
                    base = liq_price
                    if rlm.gap_detection and gap_open < liq_price:
                        base = gap_open
                        gap_fill = True
                    exit_price = base * (1 - slippage)
                    exit_reason = "liquidation"
                    liq_fill = True
                elif lo <= position["sl"]:
                    base = position["sl"]
                    if rlm.gap_detection and gap_open < position["sl"]:
                        base = gap_open
                        gap_fill = True  # gapped through the stop
                    exit_price = base * (1 - slippage)
                    exit_reason = "sl"
                elif position["tp1_hit"] and hi >= tp_val:
                    exit_price = tp_val * (1 - slippage)
                    exit_reason = "tp2"
                elif not position["tp1_hit"] and hi >= tp_val:
                    exit_price = tp_val * (1 - slippage)
                    exit_reason = "tp"
                elif prev["signal"] == -1:
                    exit_price = row["open"] * (1 - slippage)
                    exit_reason = "signal_exit"
            else:  # short
                tp_val = position["tp"]
                if liq_price is not None and hi >= liq_price and liq_price <= position["sl"]:
                    base = liq_price
                    if rlm.gap_detection and gap_open > liq_price:
                        base = gap_open
                        gap_fill = True
                    exit_price = base * (1 + slippage)
                    exit_reason = "liquidation"
                    liq_fill = True
                elif hi >= position["sl"]:
                    base = position["sl"]
                    if rlm.gap_detection and gap_open > position["sl"]:
                        base = gap_open
                        gap_fill = True
                    exit_price = base * (1 + slippage)
                    exit_reason = "sl"
                elif position["tp1_hit"] and lo <= tp_val:
                    exit_price = tp_val * (1 + slippage)
                    exit_reason = "tp2"
                elif not position["tp1_hit"] and lo <= tp_val:
                    exit_price = tp_val * (1 + slippage)
                    exit_reason = "tp"
                elif prev["signal"] == 1:
                    exit_price = row["open"] * (1 + slippage)
                    exit_reason = "signal_exit"

            # Max-hold time stop (lowest priority — only if nothing else exited)
            if (
                exit_price is None
                and max_hold_bars > 0
                and (i - position["entry_bar"]) >= max_hold_bars
            ):
                exit_price = row["close"] * (1 - slippage if side == "long" else 1 + slippage)
                exit_reason = "time_exit"

            # Drawdown de-risk: force flat in a deep drawdown (state from prev
            # bar → fill at this bar's open). Market exit (taker).
            if exit_price is None and rm.derisk_flat():
                exit_price = row["open"] * (1 - slippage if side == "long" else 1 + slippage)
                exit_reason = "derisk"

            if exit_price is not None:
                size_exit = position["size"]
                # Market (taker) exits — SL / signal flip / liquidation / time —
                # pay volume-proportional impact. TP legs rest as maker → none.
                is_market_exit = exit_reason not in ("tp", "tp1", "tp2")
                imp = _impact_fraction(size_exit, row["volume"], rlm) if is_market_exit else 0.0
                exit_impact_cost = 0.0
                if imp > 0:
                    pre_impact = exit_price
                    exit_price = exit_price * (1 - imp if side == "long" else 1 + imp)
                    exit_impact_cost = abs(pre_impact - exit_price) * size_exit

                direction = 1 if side == "long" else -1
                pnl = direction * (exit_price - position["entry"]) * size_exit
                # Fee: exit fee on remaining size + any unallocated entry-fee share
                exit_rate = maker_rate if exit_reason in ("tp", "tp1", "tp2") else fee_rate
                exit_fee = exit_price * size_exit * exit_rate
                entry_fee_share = position["entry_fee_unallocated"]
                leg_fee = exit_fee + entry_fee_share
                leg_funding = position["funding_unallocated"]  # remainder
                leg_impact = position["impact_unallocated"] + exit_impact_cost
                equity += pnl - exit_fee
                peak_equity = max(peak_equity, equity)
                # Flag gap risk when this market exit filled through a gapped open.
                gap_flag = gap_fill or (
                    is_gap and exit_reason in ("sl", "liquidation", "signal_exit")
                )

                trades.append(
                    Trade(
                        symbol=symbol,
                        side=side,
                        entry_time=position["entry_time"],
                        entry_price=position["entry"],
                        exit_time=ts,
                        exit_price=exit_price,
                        size=size_exit,
                        sl=position["sl"],
                        tp=position["tp"],
                        exit_reason=exit_reason or "unknown",
                        initial_sl=position["initial_sl"],
                        initial_tp=position["initial_tp"],
                        fee=leg_fee,
                        funding=leg_funding,
                        gap_risk=gap_flag,
                        liquidated=liq_fill,
                        impact_cost=leg_impact,
                        requested_size=position["requested_size"],
                        fill_bars=position["fill_bars"],
                    )
                )
                position = None
                cooldown_remaining = cooldown_bars
                # Track consecutive losses (net of costs); trigger timed pause at limit
                if pnl - leg_fee - leg_funding > 0:
                    consec_losses = 0
                else:
                    consec_losses += 1
                    if max_consec_losses > 0 and consec_losses >= max_consec_losses:
                        consec_pause_remaining = consec_cooldown_b
                        consec_losses = 0  # reset counter after triggering pause

        # ── Check for new entry (only if flat, cooldowns expired) ────
        if position is None and cooldown_remaining == 0 and consec_pause_remaining == 0:
            sig_val = prev["signal"]  # signal fires on prev close
            if sig_val != 0:
                side = "long" if sig_val == 1 else "short"

                # Fill on current open + slippage. Post-only entry rests at mid
                # (entry_slippage=0); taker entry crosses the spread (entry_slippage=slippage).
                entry = row["open"] * (1 + entry_slippage if side == "long" else 1 - entry_slippage)
                # Re-anchor SL/TP to actual fill price so distances are exact
                atr_val = prev["atr"]
                if pd.isna(atr_val) or atr_val == 0:
                    continue

                # Adaptive SL multiplier based on current vol regime
                vol_rank = prev.get("atr_pct_rank", float("nan"))
                sl_mult = _adaptive_sl_mult(vol_rank, p)  # (vol_rank, params)
                # TP maintains the same R:R as the default atr_tp_mult / atr_sl_mult
                tp_mult = sl_mult * (p.atr_tp_mult / p.atr_sl_mult)

                sl = entry - sl_mult * atr_val if side == "long" else entry + sl_mult * atr_val
                tp = entry + tp_mult * atr_val if side == "long" else entry - tp_mult * atr_val
                stop_dist = sl_mult * atr_val
                reward = tp_mult * atr_val

                # Risk checks (RRR is exact by construction; still validate)
                if stop_dist == 0:
                    continue
                if reward / stop_dist < rp.min_rrr - 0.01:
                    continue

                # Drawdown circuit-breaker
                dd = (peak_equity - equity) / peak_equity
                if dd > rp.max_total_dd:
                    continue

                # Dynamic-risk: don't open while the drawdown overlay says flat
                if rm.derisk_flat():
                    continue

                # (consecutive-loss pause handled via consec_pause_remaining check above)

                adx_val = prev.get("adx", float("nan"))
                adx_scale = _adx_scale(rp, None if pd.isna(adx_val) else adx_val)
                risk_amount = equity * rp.risk_per_trade * adx_scale
                # Dynamic-risk overlays (leak-free: rm state + prev-bar vol rank).
                # All multipliers are 1.0 when their flags are off.
                vol_rank = prev.get("rvol_rank", float("nan"))
                risk_amount *= rm.vol_regime_scale(vol_rank)
                risk_amount *= rm.drawdown_scale()
                risk_amount *= rm.var_scale()
                if risk_amount <= 0:
                    continue
                size = risk_amount / stop_dist
                if size <= 0:
                    continue

                # Partial TP levels
                use_partial = getattr(p, "partial_tp_enable", False)
                if use_partial:
                    tp1_dist = getattr(p, "partial_tp1_r", 1.5) * stop_dist
                    tp2_dist = getattr(p, "partial_tp2_r", 3.0) * stop_dist
                    tp1 = entry + tp1_dist if side == "long" else entry - tp1_dist
                    tp2 = entry + tp2_dist if side == "long" else entry - tp2_dist
                else:
                    tp1, tp2 = None, None

                # ── First fill ───────────────────────────────────────────
                # With partial fills, a single bar absorbs at most
                # max_vol_fraction * bar_volume of the target; the remainder is
                # carried to subsequent bars. Market (taker) entry pays impact.
                target_size = size
                if rlm.partial_fills:
                    cap = rlm.max_vol_fraction * row["volume"]
                    first_chunk = min(target_size, cap) if cap > 0 else 0.0
                    if first_chunk <= 0:
                        continue  # no liquidity this bar — retry on the next
                else:
                    first_chunk = target_size

                imp = _impact_fraction(first_chunk, row["volume"], rlm)
                fill_entry = entry * (1 + imp if side == "long" else 1 - imp)
                entry_impact = entry * imp * first_chunk  # $ impact on the first chunk

                # Entry fee on the filled notional, charged immediately. With post-only
                # entry this is the *expected* passive-execution cost (maker fill
                # blended with a taker chase on a miss); otherwise the taker fee.
                entry_fee = fill_entry * first_chunk * entry_cost_rate
                equity -= entry_fee
                n_positions += 1

                position = {
                    "side": side,
                    "entry": fill_entry,
                    "sl": sl,
                    "tp": tp,
                    "initial_sl": sl,  # entry-time SL — never changes
                    "initial_tp": tp,  # entry-time TP — never changes
                    "tp1": tp1,
                    "tp2": tp2,
                    "tp1_hit": False,
                    "size": first_chunk,
                    "entry_size": first_chunk,  # filled size (for entry-fee allocation)
                    "requested_size": target_size,
                    "pending_size": target_size - first_chunk,
                    "fill_bars": 1,
                    "fill_bars_remaining": (rlm.max_fill_bars - 1) if rlm.partial_fills else 0,
                    "entry_fee": entry_fee,  # total entry fee (allocated across exit legs)
                    "entry_fee_unallocated": entry_fee,  # remaining to attribute
                    "funding_unallocated": 0.0,  # funding paid but not yet attributed to a leg
                    "impact_unallocated": entry_impact,  # entry-side impact $ to attribute
                    "entry_time": ts,
                    "entry_bar": i,
                    "sl_dist": stop_dist,
                    "best_price": fill_entry,
                    "be_triggered": False,
                }

        # ── Mark-to-market: sample equity (incl. unrealised PnL) every bar ──
        if position is not None:
            direction = 1 if position["side"] == "long" else -1
            unrealised = direction * (row["close"] - position["entry"]) * position["size"]
            bars_in_market += 1
        else:
            unrealised = 0.0
        mtm = equity + unrealised
        equity_curve.append((ts, mtm))

        # Update dynamic-risk state at END of bar (consumed on the NEXT bar →
        # leak-free): MTM drives the drawdown de-risk state machine; the causal
        # 1-day VaR estimate drives the VaR cap.
        rm.mark_to_market(mtm)
        rm.set_var(float(row.get("var1d", 0.0)))

    # Force-close any open position at last bar
    if position is not None:
        last_row = _RowView(_cols, len(df) - 1)
        last_ts = _ts[-1]
        side = position["side"]
        size_exit = position["size"]
        # Force-close is a market (taker) fill → pays impact.
        imp = _impact_fraction(size_exit, last_row["volume"], rlm)
        base_exit = last_row["close"]
        exit_price = base_exit * (1 - imp if side == "long" else 1 + imp)
        exit_impact_cost = abs(base_exit - exit_price) * size_exit
        direction = 1 if side == "long" else -1
        pnl = direction * (exit_price - position["entry"]) * size_exit
        exit_fee = exit_price * size_exit * fee_rate
        leg_fee = exit_fee + position.get("entry_fee_unallocated", 0.0)
        leg_funding = position.get("funding_unallocated", 0.0)
        leg_impact = position.get("impact_unallocated", 0.0) + exit_impact_cost
        equity += pnl - exit_fee
        trades.append(
            Trade(
                symbol=symbol,
                side=side,
                entry_time=position["entry_time"],
                entry_price=position["entry"],
                exit_time=last_ts,
                exit_price=exit_price,
                size=size_exit,
                sl=position["sl"],
                tp=position["tp"],
                exit_reason="eod",
                initial_sl=position.get("initial_sl", position["sl"]),
                initial_tp=position.get("initial_tp", position["tp"]),
                fee=leg_fee,
                funding=leg_funding,
                impact_cost=leg_impact,
                requested_size=position.get("requested_size", size_exit),
                fill_bars=position.get("fill_bars", 1),
            )
        )
        equity_curve.append((last_ts, equity))

    # Build equity curve Series
    eq_idx = [e[0] for e in equity_curve]
    eq_val = [e[1] for e in equity_curve]
    equity_series = pd.Series(eq_val, index=eq_idx, name="equity")

    return BacktestResult(
        trades=trades,
        equity_curve=equity_series,
        params=p,
        symbol=symbol,
        bars_in_market=bars_in_market,
        total_bars=len(df) - 1,
        n_positions=n_positions,
    )


# ══════════════════════════════════════════════════════════════════════════
# Multi-symbol portfolio backtest (shared equity + shared RiskManager)
# ══════════════════════════════════════════════════════════════════════════


def _max_drawdown(curve: pd.Series) -> float:
    peak = curve.cummax()
    return float(((curve - peak) / peak).min()) if len(curve) else 0.0


def run_portfolio_backtest(
    dfs: dict,
    params=None,
    risk_params=None,
    initial_equity: float = 10_000.0,
    slippage_bps: int = SLIPPAGE_BPS,
    fee_bps: float = TAKER_FEE_BPS,
    maker_bps: float = MAKER_FEE_BPS,
    funding_bps: float = FUNDING_BPS,
) -> dict:
    """Event-driven backtest over MULTIPLE symbols sharing ONE equity pool and
    ONE RiskManager. This is what makes the portfolio-VaR and correlation-aware
    overlays meaningful: correlated names compete for one risk budget, the VaR
    cap is computed on the *combined* book's mark-to-market curve, and
    co-triggering correlated entries are discounted against each other.

    Mechanics mirror ``run_backtest`` (next-open fills + slippage, taker/maker
    fees, funding, trailing/BE stop, partial-TP, drawdown de-risk) but with a
    shared cash balance. Returns a dict: ``equity_curve`` (shared MTM Series),
    ``trades`` (all symbols), ``per_symbol`` (per-symbol trade lists),
    ``metrics``.
    """
    p = params or STRATEGY
    rp = risk_params or RISK
    slippage = slippage_bps / 10_000
    fee_rate = fee_bps / 10_000
    maker_rate = maker_bps / 10_000
    funding_rate = funding_bps / 10_000
    funding_hours = set(FUNDING_HOURS)

    # Prepare + align each symbol on the common timeline.
    prepped = {}
    for sym, raw in dfs.items():
        d = add_indicators(raw, p)
        sig = generate_signals(d, p)
        d = d.join(sig[["signal", "sl_price", "tp_price"]], how="inner")
        if len(d) == 0:
            continue
        d = _add_risk_overlays(d, rp)
        prepped[sym] = d
    if not prepped:
        return {
            "equity_curve": pd.Series(dtype=float),
            "trades": [],
            "per_symbol": {},
            "metrics": {"error": "no data"},
        }

    common = None
    for d in prepped.values():
        common = d.index if common is None else common.intersection(d.index)
    if common is None or len(common) < 3:
        return {
            "equity_curve": pd.Series(dtype=float),
            "trades": [],
            "per_symbol": {},
            "metrics": {"error": "no overlap"},
        }
    common = common.sort_values()
    aligned = {sym: d.loc[common] for sym, d in prepped.items()}

    # Pre-extract per-symbol column arrays + the timeline once, so the hot loop
    # indexes numpy arrays via _RowView instead of building a pandas Series per
    # symbol per bar (df.iloc[i]) — the same optimisation as run_backtest.
    _cols = {sym: {c: d[c].to_numpy() for c in d.columns} for sym, d in aligned.items()}
    _common = common.to_list()

    rm = RiskManager(params=rp, equity=initial_equity)
    equity = initial_equity
    positions: dict = {}
    cooldown: dict = {sym: 0 for sym in aligned}
    trades: list[Trade] = []
    per_symbol: dict = {sym: [] for sym in aligned}
    eq_times, eq_vals = [], []
    mtm_hist: list[float] = []
    n = len(common)

    def _unrealised(at_i):
        u = 0.0
        for sym, pos in positions.items():
            close = _cols[sym]["close"][at_i]
            d = 1 if pos["side"] == "long" else -1
            u += d * (close - pos["entry"]) * pos["size"]
        return u

    for i in range(1, n):
        ts = _common[i]
        for sym in cooldown:
            if cooldown[sym] > 0:
                cooldown[sym] -= 1

        # ---- manage open positions ----
        for sym in list(positions.keys()):
            pos = positions[sym]
            row = _RowView(_cols[sym], i)
            prev = _RowView(_cols[sym], i - 1)
            side = pos["side"]
            hi, lo, atr_now = row["high"], row["low"], row["atr"]

            if funding_rate > 0 and _is_funding_bar(ts, funding_hours):
                f = funding_rate * row["close"] * pos["size"]
                equity -= f
                pos["funding_unallocated"] += f

            if p.trail_enable and not pd.isna(atr_now) and atr_now > 0:
                sl_dist = pos["sl_dist"]
                if side == "long":
                    pos["best_price"] = max(pos["best_price"], hi)
                    if (
                        not pos["be_triggered"]
                        and pos["best_price"] >= pos["entry"] + p.trail_be_r * sl_dist
                    ):
                        pos["sl"] = max(pos["sl"], pos["entry"])
                        pos["be_triggered"] = True
                    if pos["be_triggered"]:
                        pos["sl"] = max(pos["sl"], pos["best_price"] - p.trail_atr_mult * atr_now)
                else:
                    pos["best_price"] = min(pos["best_price"], lo)
                    if (
                        not pos["be_triggered"]
                        and pos["best_price"] <= pos["entry"] - p.trail_be_r * sl_dist
                    ):
                        pos["sl"] = min(pos["sl"], pos["entry"])
                        pos["be_triggered"] = True
                    if pos["be_triggered"]:
                        pos["sl"] = min(pos["sl"], pos["best_price"] + p.trail_atr_mult * atr_now)

            # Does this bar also touch the stop? OHLC hides the intrabar path,
            # so a bar that touches BOTH the stop and TP1 is resolved as the
            # adverse stop — the favourable partial is NOT booked (mirrors the
            # `not sl_hit` guard in run_backtest).
            sl_hit = (side == "long" and lo <= pos["sl"]) or (side == "short" and hi >= pos["sl"])

            # partial TP1
            if not sl_hit and not pos["tp1_hit"] and pos["tp1"] is not None:
                tp1_p = pos["tp1"]
                if (side == "long" and hi >= tp1_p) or (side == "short" and lo <= tp1_p):
                    tp1_size = pos["size"] * getattr(p, "partial_tp1_pct", 0.5)
                    fill = tp1_p * (1 - slippage if side == "long" else 1 + slippage)
                    d = 1 if side == "long" else -1
                    pnl1 = d * (fill - pos["entry"]) * tp1_size
                    exit_fee1 = fill * tp1_size * maker_rate
                    entry_fee1 = pos["entry_fee"] * (tp1_size / pos["entry_size"])
                    pos["entry_fee_unallocated"] -= entry_fee1
                    leg_funding = pos["funding_unallocated"] * (tp1_size / pos["size"])
                    pos["funding_unallocated"] -= leg_funding
                    equity += pnl1 - exit_fee1
                    trades.append(
                        Trade(
                            symbol=sym,
                            side=side,
                            entry_time=pos["entry_time"],
                            entry_price=pos["entry"],
                            exit_time=ts,
                            exit_price=fill,
                            size=tp1_size,
                            sl=pos["sl"],
                            tp=tp1_p,
                            exit_reason="tp1",
                            initial_sl=pos["initial_sl"],
                            initial_tp=pos["initial_tp"],
                            fee=exit_fee1 + entry_fee1,
                            funding=leg_funding,
                        )
                    )
                    per_symbol[sym].append(trades[-1])
                    pos["size"] -= tp1_size
                    pos["sl"] = pos["entry"]
                    pos["tp"] = pos["tp2"] if pos["tp2"] else pos["tp"]
                    pos["tp1_hit"] = True
                    pos["be_triggered"] = True
                    pos["best_price"] = fill

            # OHLC bars do not reveal intrabar path. If both a stop and a target
            # are touched on the same bar, assume the adverse stop happened first
            # — the stop is checked BEFORE the TP/TP2 levels, mirroring the
            # conservative tie-break in run_backtest (and its
            # test_stop_wins_when_same_bar_also_touches_partial_tp invariant).
            exit_price = exit_reason = None
            if side == "long":
                tp_val = pos["tp"]
                if lo <= pos["sl"]:
                    exit_price, exit_reason = pos["sl"] * (1 - slippage), "sl"
                elif pos["tp1_hit"] and hi >= tp_val:
                    exit_price, exit_reason = tp_val * (1 - slippage), "tp2"
                elif not pos["tp1_hit"] and hi >= tp_val:
                    exit_price, exit_reason = tp_val * (1 - slippage), "tp"
                elif prev["signal"] == -1:
                    exit_price, exit_reason = row["open"] * (1 - slippage), "signal_exit"
            else:
                tp_val = pos["tp"]
                if hi >= pos["sl"]:
                    exit_price, exit_reason = pos["sl"] * (1 + slippage), "sl"
                elif pos["tp1_hit"] and lo <= tp_val:
                    exit_price, exit_reason = tp_val * (1 + slippage), "tp2"
                elif not pos["tp1_hit"] and lo <= tp_val:
                    exit_price, exit_reason = tp_val * (1 + slippage), "tp"
                elif prev["signal"] == 1:
                    exit_price, exit_reason = row["open"] * (1 + slippage), "signal_exit"

            if exit_price is None and rm.derisk_flat():
                exit_price = row["open"] * (1 - slippage if side == "long" else 1 + slippage)
                exit_reason = "derisk"
            if exit_price is None and i == n - 1:
                exit_price, exit_reason = row["close"], "eod"

            if exit_price is not None:
                assert exit_reason is not None  # set together with exit_price above
                d = 1 if side == "long" else -1
                pnl = d * (exit_price - pos["entry"]) * pos["size"]
                exit_rate = maker_rate if exit_reason in ("tp", "tp1", "tp2") else fee_rate
                exit_fee = exit_price * pos["size"] * exit_rate
                leg_fee = exit_fee + pos["entry_fee_unallocated"]
                equity += pnl - exit_fee
                trades.append(
                    Trade(
                        symbol=sym,
                        side=side,
                        entry_time=pos["entry_time"],
                        entry_price=pos["entry"],
                        exit_time=ts,
                        exit_price=exit_price,
                        size=pos["size"],
                        sl=pos["sl"],
                        tp=pos["tp"],
                        exit_reason=exit_reason or "unknown",
                        initial_sl=pos["initial_sl"],
                        initial_tp=pos["initial_tp"],
                        fee=leg_fee,
                        funding=pos["funding_unallocated"],
                    )
                )
                per_symbol[sym].append(trades[-1])
                del positions[sym]
                cooldown[sym] = getattr(p, "cooldown_bars", 0)

        # ---- entries for flat symbols ----
        for sym in aligned:
            if sym in positions or cooldown[sym] > 0:
                continue
            row = _RowView(_cols[sym], i)
            prev = _RowView(_cols[sym], i - 1)
            sig_val = prev["signal"]
            if sig_val == 0:
                continue
            if len(positions) >= getattr(rp, "max_open_trades", 99):
                continue
            if rm.derisk_flat():
                continue
            side = "long" if sig_val == 1 else "short"
            atr_val = prev["atr"]
            if pd.isna(atr_val) or atr_val == 0:
                continue
            entry = row["open"] * (1 + slippage if side == "long" else 1 - slippage)
            sl_mult = _adaptive_sl_mult(prev.get("atr_pct_rank", float("nan")), p)
            tp_mult = sl_mult * (p.atr_tp_mult / p.atr_sl_mult)
            stop_dist = sl_mult * atr_val
            if stop_dist == 0 or (tp_mult * atr_val) / stop_dist < rp.min_rrr - 0.01:
                continue
            sl = entry - stop_dist if side == "long" else entry + stop_dist
            tp = entry + tp_mult * atr_val if side == "long" else entry - tp_mult * atr_val
            # shared-risk sizing with overlays + correlation discount (rm sees
            # the other open positions, so correlated co-entries are discounted)
            rm.open_positions = {s: object() for s in positions}
            size = rm.size_position(
                entry,
                sl,
                symbol=sym,
                adx_value=(None if pd.isna(prev.get("adx", float("nan"))) else prev.get("adx")),
                vol_rank=prev.get("rvol_rank", float("nan")),
            )
            if size <= 0:
                continue
            size = min(size, equity / entry)  # never exceed full-equity notional per name
            if size <= 0:
                continue
            use_partial = getattr(p, "partial_tp_enable", False)
            tp1 = tp2 = None
            if use_partial:
                tp1 = (
                    entry + getattr(p, "partial_tp1_r", 1.5) * stop_dist
                    if side == "long"
                    else entry - getattr(p, "partial_tp1_r", 1.5) * stop_dist
                )
                tp2 = (
                    entry + getattr(p, "partial_tp2_r", 3.0) * stop_dist
                    if side == "long"
                    else entry - getattr(p, "partial_tp2_r", 3.0) * stop_dist
                )
            entry_fee = entry * size * fee_rate
            equity -= entry_fee
            positions[sym] = {
                "side": side,
                "entry": entry,
                "sl": sl,
                "tp": tp,
                "initial_sl": sl,
                "initial_tp": tp,
                "tp1": tp1,
                "tp2": tp2,
                "tp1_hit": False,
                "size": size,
                "entry_size": size,
                "entry_fee": entry_fee,
                "entry_fee_unallocated": entry_fee,
                "funding_unallocated": 0.0,
                "entry_time": ts,
                "entry_bar": i,
                "sl_dist": stop_dist,
                "best_price": entry,
                "be_triggered": False,
            }

        # ---- end-of-bar mark-to-market + overlay state ----
        mtm = equity + _unrealised(i)
        eq_times.append(ts)
        eq_vals.append(mtm)
        rm.mark_to_market(mtm)
        # portfolio-level VaR from the shared MTM curve (daily-sampled, causal)
        mtm_hist.append(mtm)
        if getattr(rp, "var_enable", False) and len(mtm_hist) >= 48:
            arr = np.asarray(mtm_hist[::24], dtype=float)
            if arr.size >= 3:
                dret = np.diff(arr) / arr[:-1]
                rm.set_var(
                    historical_var(
                        dret[-getattr(rp, "var_window", 252) :], getattr(rp, "var_confidence", 0.95)
                    )
                )

    equity_curve = pd.Series(eq_vals, index=pd.DatetimeIndex(eq_times, name="ts"))
    rets = equity_curve.pct_change().dropna()
    sharpe_daily = 0.0
    if isinstance(equity_curve.index, pd.DatetimeIndex) and len(equity_curve) > 2:
        daily = equity_curve.resample("1D").last().ffill()
        dret = daily.pct_change().dropna()
        if len(dret) > 1 and dret.std() > 0:
            sharpe_daily = float(dret.mean() / dret.std() * _ANN_SQRT_DAYS)
    metrics = {
        "total_return": (
            float(equity_curve.iloc[-1] / equity_curve.iloc[0] - 1.0) if len(equity_curve) else 0.0
        ),
        "sharpe_daily": sharpe_daily,
        "max_drawdown": _max_drawdown(equity_curve),
        "n_trades": len(trades),
        "final_equity": float(equity_curve.iloc[-1]) if len(equity_curve) else initial_equity,
    }
    return {
        "equity_curve": equity_curve,
        "trades": trades,
        "per_symbol": per_symbol,
        "metrics": metrics,
    }
