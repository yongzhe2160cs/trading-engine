"""
Delta-Neutral Funding-Rate Arbitrage.

On a perpetual swap, longs pay shorts (or vice-versa) a *funding rate* every
settlement interval (Bybit: every 8h). A market-neutral book that is

    SHORT 1 unit of the perp  +  LONG 1 unit of the spot (or another venue)

has ~zero price exposure (the legs cancel) but *collects* the funding whenever
the funding rate is positive (the usual state in a bull-biased crypto market,
where leveraged longs crowd the perp and pay to stay long).

Net edge per interval (as a fraction of notional):

    funding_received  -  borrow_cost  -  amortised_round_trip_cost

We enter the neutral position only when the trailing funding rate clears a
threshold that covers costs, and exit when it decays below a floor. This module
provides the economics + a backtest over a historical funding-rate series; a
best-effort Bybit downloader for that series lives in
`data/download_funding.py`.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd

# Default fallback. Historically Bybit settled funding every 8h (3×/day); as of
# 2024 many linear perps (BTC/ETH/SOL) settle every 4h (6×/day). Annualisation
# should be driven by the actual timestamp spacing — see infer_intervals_per_year
# — and this constant is only the fallback when a series has no DatetimeIndex.
INTERVALS_PER_YEAR = 3 * 365


def infer_intervals_per_year(index, fallback: int = INTERVALS_PER_YEAR) -> int:
    """Infer settlements/year from a DatetimeIndex's median spacing.

    Robust to the 8h→4h cadence change and to occasional gaps. Falls back to
    `fallback` if the index is not datetime-like or has < 2 points.
    """
    import pandas as pd
    if not isinstance(index, pd.DatetimeIndex) or len(index) < 2:
        return fallback
    med = index.to_series().diff().dropna().median()
    hours = med.total_seconds() / 3600.0
    if hours <= 0:
        return fallback
    return int(round(24.0 / hours * 365))


@dataclass
class FundingArbParams:
    """Configuration for the delta-neutral funding-rate carry strategy.

    Harvests perpetual funding by holding a perp leg hedged with the opposite
    spot leg, entering/exiting on funding-rate thresholds with hysteresis.
    (Refuted at real costs — see results/FUNDING_ARB_FINDINGS.md.)

    Attributes:
        entry_rate: Open when smoothed per-interval funding ≥ this (1 bp/8h ≈
            11% APR).
        exit_rate: Close when funding decays below this (hysteresis band).
        smooth: Smooth funding over N intervals before deciding.
        fee_bps: Taker fee per leg per fill (open + close = 4 fills total).
        slippage_bps: Slippage per leg per fill, in bps.
        spot_borrow_apr: Annual cost to fund the long-spot leg (0 if self-funded).
        n_legs: Number of legs (perp + spot = 2).
        allow_negative: Also harvest negative funding via the reversed book.
    """
    entry_rate: float = 0.0001     # enter when per-interval funding ≥ this (1 bp/8h ≈ 11% APR)
    exit_rate: float = 0.00002     # exit when funding decays below this (hysteresis)
    smooth: int = 3                # smooth funding over N intervals before deciding
    fee_bps: float = 5.5           # taker fee per leg per fill (open+close = 4 fills total)
    slippage_bps: float = 2.0      # per leg per fill
    spot_borrow_apr: float = 0.0   # cost to fund the long-spot leg (0 if self-funded)
    n_legs: int = 2                # perp + spot
    allow_negative: bool = True    # also harvest negative funding via the reversed book


def funding_apr(rate_per_interval: pd.Series,
                intervals_per_year: int | None = None) -> pd.Series:
    """Annualise a per-interval funding rate (simple, non-compounded).

    If `intervals_per_year` is None, infer it from the series' index spacing.
    """
    if intervals_per_year is None:
        intervals_per_year = infer_intervals_per_year(rate_per_interval.index)
    return rate_per_interval * intervals_per_year


def round_trip_cost(p: FundingArbParams) -> float:
    """Total open+close transaction cost as a fraction of notional.

    Each leg is opened and closed → 2 fills per leg. Cost per fill = fee+slippage.
    """
    per_fill = (p.fee_bps + p.slippage_bps) / 10_000.0
    return p.n_legs * 2 * per_fill


def funding_arb_signals(funding: pd.Series, params: FundingArbParams | None = None) -> pd.DataFrame:
    """
    Given a per-interval funding-rate series, decide when to hold the neutral book.

    Returns a DataFrame aligned to `funding.index`:
        smoothed  : smoothed funding rate
        side      : +1 = short-perp/long-spot (harvest positive funding),
                    -1 = long-perp/short-spot (harvest negative funding), 0 = flat
        holding   : bool, position open this interval

    Hysteresis: open when |smoothed| ≥ entry_rate, stay open until |smoothed| <
    exit_rate, then close. Avoids churning around the threshold.
    """
    p = params or FundingArbParams()
    sm = funding.rolling(p.smooth, min_periods=1).mean()

    side = np.zeros(len(sm))
    holding = np.zeros(len(sm), dtype=bool)
    cur = 0
    vals = sm.to_numpy()
    for i, v in enumerate(vals):
        if cur == 0:
            if v >= p.entry_rate:
                cur = 1
            elif p.allow_negative and v <= -p.entry_rate:
                cur = -1
        else:
            # exit when funding magnitude (in our favour) decays below floor
            favour = v if cur == 1 else -v
            if favour < p.exit_rate:
                cur = 0
        side[i] = cur
        holding[i] = cur != 0

    return pd.DataFrame({"smoothed": sm, "side": side, "holding": holding},
                        index=funding.index)


def backtest_funding_arb(funding: pd.Series,
                         params: FundingArbParams | None = None,
                         initial_equity: float = 10_000.0) -> dict:
    """
    Backtest the delta-neutral funding harvest over a per-interval funding series.

    Per interval while holding, the book collects `side * funding` (positive when
    we're on the receiving side) minus the per-interval borrow cost. A round-trip
    transaction cost is charged once on each open→close cycle. Price PnL on the
    two legs is assumed to net to ~0 (true delta-neutral), so it is omitted.
    """
    p = params or FundingArbParams()
    sig = funding_arb_signals(funding, p)
    side = sig["side"]

    ipy = infer_intervals_per_year(funding.index)
    borrow_per_interval = p.spot_borrow_apr / ipy
    gross = side * funding                      # funding collected on the favourable side
    carry = gross - (sig["holding"] * borrow_per_interval)

    # Transaction cost charged on each transition into a *new* position cycle
    # (i.e. flat→open). round_trip covers both the open and the eventual close.
    opened = (side != 0) & (side.shift(1).fillna(0) == 0)
    tcost = opened.astype(float) * round_trip_cost(p)

    net = (carry - tcost).fillna(0.0)
    equity = initial_equity * (1.0 + net).cumprod()

    active = net[sig["holding"]]
    n_int = int(sig["holding"].sum())
    mean = active.mean() if len(active) else 0.0
    std = active.std(ddof=0) if len(active) else 0.0
    sharpe = (mean / std * np.sqrt(ipy)) if std > 0 else 0.0

    roll_max = equity.cummax()
    max_dd = float(((equity - roll_max) / roll_max).min()) if len(equity) else 0.0
    total_return = float(equity.iloc[-1] / initial_equity - 1.0) if len(equity) else 0.0
    years = max(len(funding) / ipy, 1e-9)
    apr = (1.0 + total_return) ** (1.0 / years) - 1.0 if total_return > -1 else -1.0

    n_cycles = int(opened.sum())
    return {
        "total_return": total_return,
        "apr": apr,
        "sharpe": float(sharpe),
        "max_drawdown": max_dd,
        "intervals_held": n_int,
        "total_intervals": len(funding),
        "exposure": n_int / len(funding) if len(funding) else 0.0,
        "n_cycles": n_cycles,
        "intervals_per_year": ipy,
        "gross_funding": float(gross[sig["holding"]].sum()),
        "total_tcost": float(tcost.sum()),
        "total_borrow": float((sig["holding"] * borrow_per_interval).sum()),
        "final_equity": float(equity.iloc[-1]) if len(equity) else initial_equity,
        "equity_curve": equity,
    }
