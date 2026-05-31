"""
Reporting analytics for the deployable TSMOM book — the number-crunching behind
the dashboard's Signals / Analytics tabs and the CSV export.

Everything here is *causal and deterministic*: it reads the cached real OHLCV,
re-derives the same vol-targeted positions the live book would hold
(``strategy.tsmom``), and decomposes the resulting per-bar net returns. Nothing
here places orders or looks ahead — the position at bar t is the one decided at
the close of t (already rebalance-forward-filled), earning over t -> t+1.

Public surface (all pure functions, easy to unit-test on synthetic series):
    signal_strengths(data, params)        live signal table for /api/signals
    book_panel(data, params, ...)         per-asset positions + net returns + book
    attribution(data, params, ...)        return broken down 4 ways
    drawdown_periods(equity, ...)          peak/trough/recovery table
    buy_and_hold(close, index, equity0)    B&H equity aligned to the book
    benchmark_stats(strat_ret, bench_ret)  alpha / beta / information ratio
    efficiency_ratio(close, window)        Kaufman trend/chop regime measure
    trade_ledger(data, params, ...)        round-trip trades for CSV export
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from strategy.tsmom import (
    TsmomParams,
    tsmom_signals,
    tsmom_net_returns,
)

# ── Live signal strength ───────────────────────────────────────────────────────


def signal_strengths(data: dict, params: TsmomParams | None = None) -> list[dict]:
    """One row per asset describing the *current* TSMOM signal: the raw trailing
    momentum, the vol-targeted target exposure, and a 0-100 ``strength`` score
    (|target| as a fraction of the leverage cap). This is the live read a desk
    looks at — the last bar's already-rebalanced decision."""
    p = params or TsmomParams()
    out: list[dict] = []
    for sym, df in data.items():
        close = df["close"].astype(float)
        sig = tsmom_signals(df, p)
        last = sig.iloc[-1]
        pos = float(last["position"])
        # Raw trailing return over the lookback — the momentum the sign keys off.
        lb = p.lookback
        momentum = (
            float(close.iloc[-1] / close.iloc[-1 - lb] - 1.0) if len(close) > lb else float("nan")
        )
        cap = p.max_leverage or 1.0
        strength = min(abs(pos) / cap, 1.0) * 100.0 if cap else 0.0
        out.append(
            {
                "symbol": sym,
                "asof": df.index[-1],
                "momentum": momentum,
                "direction": float(last["direction"]),
                "vol": float(last["vol"]) if pd.notna(last["vol"]) else float("nan"),
                "weight": float(last["weight"]),
                "position": pos,
                "side": "LONG" if pos > 0 else "SHORT" if pos < 0 else "FLAT",
                "strength": strength,
            }
        )
    return out


# ── Per-asset panel (the building block for attribution & benchmark) ────────────


def book_panel(
    data: dict,
    params: TsmomParams | None = None,
    fee_bps: float = 5.5,
    slippage_bps: float = 5.0,
    funding_bps: float = 0.0,
) -> dict:
    """Align every leg on the common index and return the matrices the rest of
    this module decomposes:

        positions : DataFrame [bars x assets] of held target exposure
        net       : DataFrame [bars x assets] of per-bar net returns
        close     : DataFrame [bars x assets] of close prices
        contrib   : net / n_assets — each leg's additive share of the equal-capital
                    book return on that bar (so ``contrib.sum(axis=1)`` is the book
                    per-bar return)
        book_ret  : Series, the equal-capital book per-bar return
        equity    : Series, book equity (compounded, $1 base scaled by caller)
    """
    p = params or TsmomParams()
    positions, nets, closes = {}, {}, {}
    for sym, df in data.items():
        sig = tsmom_signals(df, p)
        positions[sym] = sig["position"]
        nets[sym] = tsmom_net_returns(df, p, fee_bps, slippage_bps, funding_bps)
        closes[sym] = df["close"].astype(float)

    net = pd.DataFrame(nets).dropna(how="any")
    if net.empty:
        return {"error": "no overlapping bars across assets"}
    idx = net.index
    positions = pd.DataFrame(positions).reindex(idx)
    closes = pd.DataFrame(closes).reindex(idx)

    n_assets = net.shape[1]
    contrib = net / n_assets
    book_ret = contrib.sum(axis=1)
    equity = (1.0 + book_ret).cumprod()
    return {
        "positions": positions,
        "net": net,
        "close": closes,
        "contrib": contrib,
        "book_ret": book_ret,
        "equity": equity,
        "n_assets": n_assets,
    }


# ── Regime classification (strategy-independent) ────────────────────────────────


def efficiency_ratio(close: pd.Series, window: int = 168) -> pd.Series:
    """Kaufman efficiency ratio: |net move over window| / sum of |bar moves|, in
    [0, 1]. ~1 = a clean directional trend, ~0 = chop that round-trips. A
    strategy-independent regime label, so attribution by regime is not circular."""
    change = (close - close.shift(window)).abs()
    path = close.diff().abs().rolling(window).sum()
    return (change / path).replace([np.inf, -np.inf], np.nan)


def regime_labels(close: pd.DataFrame, window: int = 168, threshold: float = 0.30) -> pd.DataFrame:
    """Per-asset 'trending' / 'choppy' label aligned to ``close``. Trending iff
    the efficiency ratio over ``window`` bars is >= ``threshold``."""
    er = close.apply(lambda c: efficiency_ratio(c, window))
    return er.ge(threshold).where(er.notna())


# ── Performance attribution ─────────────────────────────────────────────────────


def _bucketise(contrib: pd.DataFrame, labels: pd.DataFrame, names: dict) -> list[dict]:
    """Sum each leg's additive return contribution into the buckets named by the
    per-cell ``labels`` frame (same shape as ``contrib``). Returns rows sorted by
    contribution descending, each with its share of the total."""
    flat_c = contrib.values.ravel()
    flat_l = labels.values.ravel()
    sums: dict = {}
    counts: dict = {}
    for c, l in zip(flat_c, flat_l):
        if l is None or (isinstance(l, float) and np.isnan(l)):
            continue
        key = names.get(l, l) if not isinstance(l, str) else l
        sums[key] = sums.get(key, 0.0) + float(c)
        counts[key] = counts.get(key, 0) + 1
    total = sum(sums.values())
    rows = [
        {
            "bucket": k,
            "contribution": round(v, 6),
            "pct_of_total": round(v / total, 4) if total else 0.0,
            "n_bars": counts[k],
        }
        for k, v in sums.items()
    ]
    return sorted(rows, key=lambda r: r["contribution"], reverse=True)


def attribution(
    data: dict,
    params: TsmomParams | None = None,
    fee_bps: float = 5.5,
    slippage_bps: float = 5.0,
    funding_bps: float = 0.0,
    regime_window: int = 168,
    regime_threshold: float = 0.30,
) -> dict:
    """Decompose the book's total return four independent ways: by asset, by
    signal direction (long vs short leg), by calendar year, and by market regime
    (trending vs choppy). Each breakdown is additive — its contributions sum to
    the book's additive total return — so the shares are directly comparable."""
    panel = book_panel(data, params, fee_bps, slippage_bps, funding_bps)
    if "error" in panel:
        return panel
    contrib = panel["contrib"]
    positions = panel["positions"]
    closes = panel["close"]
    idx = contrib.index

    # By asset — each column is already one asset.
    by_asset = [
        {
            "bucket": sym,
            "contribution": round(float(contrib[sym].sum()), 6),
            "pct_of_total": (
                round(float(contrib[sym].sum() / contrib.values.sum()), 4)
                if contrib.values.sum()
                else 0.0
            ),
            "n_bars": int((positions[sym] != 0).sum()),
        }
        for sym in contrib.columns
    ]
    by_asset.sort(key=lambda r: r["contribution"], reverse=True)

    # By direction — label each cell by the sign of that leg's held position.
    dir_labels = np.sign(positions).replace({1.0: "long", -1.0: "short", 0.0: None})[
        contrib.columns
    ]
    by_direction = _bucketise(contrib, dir_labels, {})

    # By regime — trending vs choppy per asset/bar (strategy-independent).
    reg = regime_labels(closes, regime_window, regime_threshold)
    reg_named = reg.replace({True: "trending", False: "choppy"}).reindex(columns=contrib.columns)
    by_regime = _bucketise(contrib, reg_named, {})

    # By year — book per-bar return grouped by calendar year.
    book_ret = panel["book_ret"]
    total = float(book_ret.sum())
    by_year = []
    for yr, grp in book_ret.groupby(idx.year):
        s = float(grp.sum())
        by_year.append(
            {
                "bucket": str(int(yr)),
                "contribution": round(s, 6),
                "pct_of_total": round(s / total, 4) if total else 0.0,
                "n_bars": int(len(grp)),
            }
        )

    return {
        "total_return_additive": round(total, 6),
        "total_return_compound": round(float(panel["equity"].iloc[-1] - 1.0), 6),
        "by_asset": by_asset,
        "by_direction": by_direction,
        "by_year": by_year,
        "by_regime": by_regime,
        "config": {"regime_window": regime_window, "regime_threshold": regime_threshold},
    }


# ── Drawdown anatomy ────────────────────────────────────────────────────────────


def drawdown_periods(
    equity: pd.Series, top: int | None = None, min_depth: float = 0.005
) -> list[dict]:
    """Every distinct underwater episode of the equity curve, each described by
    its peak (start) date, trough date, recovery date (None if still underwater),
    depth (negative fraction) and durations. Episodes shallower than ``min_depth``
    are dropped as noise; the rest are returned deepest-first (capped at ``top``).

    A period runs from the last equity high before the dip, through the lowest
    point, to the first bar that reclaims the prior high.
    """
    equity = equity.dropna()
    if equity.empty:
        return []
    periods: list[dict] = []
    peak_val = float(equity.iloc[0])
    peak_date = equity.index[0]
    in_dd = False
    start_date = peak_date
    start_peak = peak_val
    trough_val = peak_val
    trough_date = peak_date

    for date, val in equity.items():
        val = float(val)
        if val >= peak_val:
            if in_dd:
                periods.append(
                    _dd_row(start_date, start_peak, trough_date, trough_val, date, ongoing=False)
                )
                in_dd = False
            peak_val = val
            peak_date = date
        else:
            if not in_dd:
                in_dd = True
                start_date = peak_date
                start_peak = peak_val
                trough_val = val
                trough_date = date
            elif val < trough_val:
                trough_val = val
                trough_date = date

    if in_dd:  # still underwater at the end of the series — not yet recovered
        periods.append(_dd_row(start_date, start_peak, trough_date, trough_val, None, ongoing=True))

    periods = [p for p in periods if abs(p["depth"]) >= min_depth]
    periods.sort(key=lambda r: r["depth"])  # most negative (deepest) first
    return periods[:top] if top else periods


def _dd_row(start_date, start_peak, trough_date, trough_val, recovery_date, ongoing: bool) -> dict:
    depth = (trough_val - start_peak) / start_peak if start_peak else 0.0
    to_trough_days = (
        pd.Timestamp(trough_date) - pd.Timestamp(start_date)
    ).total_seconds() / 86400.0
    if recovery_date is not None:
        total_days = (
            pd.Timestamp(recovery_date) - pd.Timestamp(start_date)
        ).total_seconds() / 86400.0
        recovery_days = (
            pd.Timestamp(recovery_date) - pd.Timestamp(trough_date)
        ).total_seconds() / 86400.0
    else:
        total_days = None
        recovery_days = None
    return {
        "start": str(start_date),
        "trough": str(trough_date),
        "recovery": str(recovery_date) if recovery_date is not None else None,
        "ongoing": ongoing,
        "depth": round(float(depth), 6),
        "days_to_trough": to_trough_days,
        "recovery_days": round(recovery_days, 2) if recovery_days is not None else None,
        "duration_days": round(total_days, 2) if total_days is not None else None,
    }


# ── Buy-and-hold benchmark ──────────────────────────────────────────────────────


def buy_and_hold(
    close: pd.Series, index: pd.DatetimeIndex, initial_equity: float = 1.0
) -> pd.Series:
    """Buy-and-hold equity for ``close`` reindexed onto the book's ``index``
    (forward-filled), normalised so the first bar equals ``initial_equity``."""
    aligned = close.reindex(index, method="ffill")
    aligned = aligned.bfill()  # only fills a leading gap before the series starts
    base = aligned.iloc[0]
    return initial_equity * aligned / base if base else aligned * 0.0


def benchmark_stats(
    strat_ret: pd.Series, bench_ret: pd.Series, bars_per_year: int = 24 * 365
) -> dict:
    """CAPM-style stats of a strategy return series vs a benchmark return series
    (both per-bar, aligned on their common index):

        beta              sensitivity to the benchmark (cov / var)
        alpha_ann         annualised excess over beta*benchmark
        information_ratio annualised mean active return / tracking error
        correlation       Pearson r of the two return streams
        up/down capture   strat mean return in benchmark up vs down bars
    """
    df = pd.DataFrame({"s": strat_ret, "b": bench_ret}).dropna()
    if len(df) < 2:
        return {"error": "not enough overlapping return observations"}
    s, b = df["s"], df["b"]
    var_b = float(b.var(ddof=0))
    beta = float(np.cov(s, b, ddof=0)[0, 1] / var_b) if var_b > 0 else 0.0
    alpha_bar = float(s.mean() - beta * b.mean())
    active = s - b
    te = float(active.std(ddof=0))
    info_ratio = (active.mean() / te * np.sqrt(bars_per_year)) if te > 0 else 0.0
    corr = float(s.corr(b)) if s.std(ddof=0) > 0 and b.std(ddof=0) > 0 else 0.0

    up = b > 0
    down = b < 0
    up_capture = float(s[up].mean() / b[up].mean()) if up.any() and b[up].mean() != 0 else 0.0
    down_capture = (
        float(s[down].mean() / b[down].mean()) if down.any() and b[down].mean() != 0 else 0.0
    )

    return {
        "beta": round(beta, 4),
        "alpha_ann": round(alpha_bar * bars_per_year, 6),
        "information_ratio": round(float(info_ratio), 4),
        "correlation": round(corr, 4),
        "up_capture": round(up_capture, 4),
        "down_capture": round(down_capture, 4),
        "n_obs": int(len(df)),
    }


# ── Trade ledger (for CSV export) ───────────────────────────────────────────────


def trade_ledger(data: dict, params: TsmomParams | None = None) -> list[dict]:
    """Reconstruct round-trip trades from the held position path of each leg: a
    trade opens when the signed position becomes non-zero (or flips sign) and
    closes on the next sign change / flat. Each row is one closed position with
    its realised directional return — the operational ledger a vol-targeted book
    produces, and the rows exported to CSV.
    """
    p = params or TsmomParams()
    rows: list[dict] = []
    for sym, df in data.items():
        sig = tsmom_signals(df, p)
        close = df["close"].astype(float)
        pos = sig["position"]
        side = np.sign(pos.values)
        idx = df.index

        i = 0
        n = len(side)
        while i < n:
            if side[i] == 0:
                i += 1
                continue
            run_side = side[i]
            j = i
            while j + 1 < n and side[j + 1] == run_side:
                j += 1
            # Position held from bar i.. j inclusive; exit at the next bar's close
            # (the bar the flip is acted on), or the last close if it runs to the end.
            entry_price = float(close.iloc[i])
            exit_i = min(j + 1, n - 1)
            exit_price = float(close.iloc[exit_i])
            direction = 1 if run_side > 0 else -1
            ret = direction * (exit_price / entry_price - 1.0) if entry_price else 0.0
            rows.append(
                {
                    "symbol": sym,
                    "side": "LONG" if direction > 0 else "SHORT",
                    "entry_time": str(idx[i]),
                    "exit_time": str(idx[exit_i]),
                    "entry_price": round(entry_price, 6),
                    "exit_price": round(exit_price, 6),
                    "bars_held": int(exit_i - i),
                    "avg_target": round(float(pos.iloc[i : j + 1].mean()), 4),
                    "return_pct": round(ret * 100.0, 4),
                }
            )
            i = j + 1
    rows.sort(key=lambda r: r["entry_time"])
    return rows
