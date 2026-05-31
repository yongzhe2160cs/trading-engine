#!/usr/bin/env python3
"""
Multi-symbol dry-run: BTC/USDT + ETH/USDT trading simultaneously.

Uses regime-switching synthetic prices with BTC/ETH correlation (~0.80).
Demonstrates portfolio-level risk controls:
  - Shared RiskManager across both symbols
  - max_open_trades=3 portfolio cap
  - max_symbol_daily_loss=2% per-symbol circuit breaker

Usage:
    python run_dryrun_multi.py [--days 60] [--equity 10000]
"""

import sys
import argparse
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from config.settings import STRATEGY, RISK
from strategy.indicators import add_indicators
from strategy.signals import generate_signals
from risk.manager import RiskManager, Position
from utils.logger import get_logger

log = get_logger("dryrun_multi")

SLIPPAGE = 0.0005


# ── Synthetic correlated OHLCV ─────────────────────────────────────────────────


def make_correlated_series(
    days: int = 60,
    seed: int = 42,
    symbols: list | None = None,
) -> dict[str, pd.DataFrame]:
    """
    Generate correlated hourly OHLCV for multiple assets.
    Assets share a common market factor; idiosyncratic vol adds diversity.
    """
    if symbols is None:
        symbols = [
            ("BTC/USDT:USDT", 95_000, 0.007, 0.003),
            ("ETH/USDT:USDT", 3_500, 0.008, 0.004),
        ]

    n = days * 24
    rng = np.random.default_rng(seed)

    # Regime schedule (shared across assets)
    regimes = []
    i = 0
    while i < n:
        mode = rng.choice(["bull", "bear", "chop"], p=[0.40, 0.20, 0.40])
        length = int(rng.uniform(100, 400))
        regimes.extend([mode] * min(length, n - i))
        i += min(length, n - i)

    mu_m = {"bull": 0.0006, "bear": -0.0004, "chop": 0.0001}
    sig_m = {"bull": 0.007, "bear": 0.009, "chop": 0.005}

    # Common market factor
    market_log_ret = np.array(
        [(mu_m[r] - 0.5 * sig_m[r] ** 2) + sig_m[r] * rng.normal() for r in regimes]
    )

    idx = pd.date_range(
        end=datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0),
        periods=n,
        freq="1h",
    )

    result = {}
    for sym, start_price, common_beta, idio_vol in symbols:
        idio_ret = rng.normal(0, idio_vol, n)
        log_ret = common_beta * market_log_ret / sig_m["bull"] + idio_ret
        prices = np.clip(start_price * np.exp(np.cumsum(log_ret)), 1, None)
        cr = np.abs(rng.normal(0, 0.005, n))
        highs = prices * (1 + cr)
        lows = prices * (1 - cr)
        opens = np.roll(prices, 1)
        opens[0] = prices[0]
        volume = rng.lognormal(12, 0.5, n) * 200

        result[sym] = pd.DataFrame(
            {"open": opens, "high": highs, "low": lows, "close": prices, "volume": volume},
            index=idx,
        )
    return result


# ── Mock broker (multi-symbol) ─────────────────────────────────────────────────


class PortfolioMockBroker:
    def __init__(self, equity: float):
        self.equity = equity
        self._order_seq = 0
        self.order_history = []

    def place_order(self, symbol, side, size, sl, tp, entry) -> dict:
        self._order_seq += 1
        oid = f"MULTI-{self._order_seq:05d}"
        o = {
            "id": oid,
            "symbol": symbol,
            "side": side,
            "size": size,
            "entry": round(entry, 4),
            "sl": round(sl, 4),
            "tp": round(tp, 4),
        }
        self.order_history.append({**o, "status": "open"})
        return o

    def close_order(self, oid, exit_price, reason, pnl):
        self.equity += pnl
        for o in self.order_history:
            if o["id"] == oid and o["status"] == "open":
                o.update(
                    {
                        "status": "closed",
                        "exit": round(exit_price, 4),
                        "reason": reason,
                        "pnl": round(pnl, 2),
                    }
                )
                break


# ── Main loop ──────────────────────────────────────────────────────────────────


def run_multi(days: int = 60, initial_equity: float = 10_000):
    print("\n" + "=" * 70)
    print("  MULTI-SYMBOL DRY-RUN  —  BTC + ETH")
    print("=" * 70)
    print("  Symbols  : BTC/USDT:USDT, ETH/USDT:USDT")
    print(f"  Period   : last {days} days (1h candles)")
    print(f"  Equity   : ${initial_equity:,.0f} USDT")
    print(
        f"  Controls : max_open={RISK.max_open_trades}  "
        f"daily_halt={RISK.max_daily_loss:.0%}  "
        f"sym_loss={RISK.max_symbol_daily_loss:.0%}"
    )
    print("=" * 70 + "\n")

    data = make_correlated_series(days=days)
    broker = PortfolioMockBroker(equity=initial_equity)
    risk = RiskManager(params=RISK, equity=initial_equity)

    # Pre-compute indicators for each symbol
    dfs: dict[str, pd.DataFrame] = {}
    for sym, df_raw in data.items():
        df = add_indicators(df_raw, STRATEGY)
        sig = generate_signals(df, STRATEGY)
        dfs[sym] = df.join(sig[["signal", "sl_price", "tp_price"]], how="inner")

    # Align on common index
    common_idx = dfs[list(dfs.keys())[0]].index
    for sym in list(dfs.keys())[1:]:
        common_idx = common_idx.intersection(dfs[sym].index)

    positions: dict[str, dict] = {}  # symbol → position state
    equity_log: list[float] = []
    trade_log: list[dict] = []
    warmup = 200

    for tick in range(warmup, len(common_idx)):
        ts = common_idx[tick]
        risk.update_equity(broker.equity)
        equity_log.append(broker.equity)

        for sym in dfs:
            df = dfs[sym]
            if ts not in df.index:
                continue
            i = df.index.get_loc(ts)
            curr = df.iloc[i]
            prev = df.iloc[i - 1]
            hi, lo = curr["high"], curr["low"]
            atr_v = curr["atr"]

            # ── Manage open position ────────────────────────────────
            if sym in positions:
                pos = positions[sym]
                side = pos["side"]
                ep = pos["entry"]
                tp_p = pos["tp"]
                oid = pos["order_id"]

                # Trailing stop update
                if STRATEGY.trail_enable and not pd.isna(atr_v) and atr_v > 0:
                    sl_dist = pos["sl_dist"]
                    if side == "long":
                        pos["best_price"] = max(pos["best_price"], hi)
                        if (
                            not pos["be_triggered"]
                            and pos["best_price"] >= ep + STRATEGY.trail_be_r * sl_dist
                        ):
                            pos["sl"] = max(pos["sl"], ep)
                            pos["be_triggered"] = True
                        if pos["be_triggered"]:
                            t_sl = pos["best_price"] - STRATEGY.trail_atr_mult * atr_v
                            if t_sl > pos["sl"]:
                                pos["sl"] = t_sl
                    else:
                        pos["best_price"] = min(pos["best_price"], lo)
                        if (
                            not pos["be_triggered"]
                            and pos["best_price"] <= ep - STRATEGY.trail_be_r * sl_dist
                        ):
                            pos["sl"] = min(pos["sl"], ep)
                            pos["be_triggered"] = True
                        if pos["be_triggered"]:
                            t_sl = pos["best_price"] + STRATEGY.trail_atr_mult * atr_v
                            if t_sl < pos["sl"]:
                                pos["sl"] = t_sl

                sl_p = pos["sl"]
                exit_price = exit_reason = None
                if side == "long":
                    if lo <= sl_p:
                        exit_price, exit_reason = sl_p * (1 - SLIPPAGE), "stop_loss"
                    elif hi >= tp_p:
                        exit_price, exit_reason = tp_p * (1 - SLIPPAGE), "take_profit"
                    elif prev["signal"] == -1:
                        exit_price, exit_reason = curr["open"] * (1 - SLIPPAGE), "signal_flip"
                else:
                    if hi >= sl_p:
                        exit_price, exit_reason = sl_p * (1 + SLIPPAGE), "stop_loss"
                    elif lo <= tp_p:
                        exit_price, exit_reason = tp_p * (1 + SLIPPAGE), "take_profit"
                    elif prev["signal"] == 1:
                        exit_price, exit_reason = curr["open"] * (1 + SLIPPAGE), "signal_flip"

                if exit_price is not None:
                    direction = 1 if side == "long" else -1
                    pnl = direction * (exit_price - ep) * pos["size"]
                    pnl_pct = direction * (exit_price - ep) / ep
                    broker.close_order(oid, exit_price, exit_reason, pnl)
                    risk.close_position(sym)
                    risk.record_trade_pnl(sym, pnl)  # per-symbol daily P&L tracking
                    del positions[sym]

                    win = "WIN ✅" if pnl > 0 else "LOSS ❌"
                    sym_short = sym.split("/")[0]
                    print(
                        f"  [{ts.strftime('%m-%d %H:%M')}] {sym_short:3s} CLOSE {side.upper():5s} "
                        f"@ {exit_price:>10,.2f}  "
                        f"PnL: {pnl:>+8.2f} USDT ({pnl_pct:>+.2%})  "
                        f"{exit_reason:<14} {win}"
                    )
                    print(
                        f"            Portfolio: ${broker.equity:>10,.2f} USDT  "
                        f"[{len(positions)} open positions]\n"
                    )
                    trade_log.append(
                        {
                            "sym": sym,
                            "side": side,
                            "pnl": pnl,
                            "pnl_pct": pnl_pct,
                            "reason": exit_reason,
                        }
                    )
                    continue  # don't open new position on same bar as exit
                continue  # position still open — skip entry check

            # ── Check new entry ─────────────────────────────────────
            ok, reason = risk.can_trade(symbol=sym)
            if not ok:
                continue

            sig_val = prev["signal"]
            if sig_val == 0:
                continue

            side = "long" if sig_val == 1 else "short"
            entry = curr["open"] * (1 + SLIPPAGE if side == "long" else 1 - SLIPPAGE)
            if pd.isna(atr_v) or atr_v == 0:
                continue

            sl_dist = STRATEGY.atr_sl_mult * atr_v
            sl = entry - sl_dist if side == "long" else entry + sl_dist
            tp = (
                entry + STRATEGY.atr_tp_mult * atr_v
                if side == "long"
                else entry - STRATEGY.atr_tp_mult * atr_v
            )
            sz = risk.size_position(entry, sl, symbol=sym)
            if sz <= 0:
                continue

            order = broker.place_order(sym, side, sz, sl, tp, entry)
            risk.register_position(
                Position(
                    symbol=sym,
                    side=side,
                    entry=entry,
                    sl=sl,
                    tp=tp,
                    size=sz,
                    entry_time=ts,
                    sl_dist=sl_dist,
                    best_price=entry,
                    be_triggered=False,
                )
            )
            positions[sym] = {
                "side": side,
                "entry": entry,
                "sl": sl,
                "tp": tp,
                "size": sz,
                "order_id": order["id"],
                "sl_dist": sl_dist,
                "best_price": entry,
                "be_triggered": False,
            }

            sym_short = sym.split("/")[0]
            rr = abs(tp - entry) / sl_dist
            print(
                f"  [{ts.strftime('%m-%d %H:%M')}] {sym_short:3s} ENTER {side.upper():5s} "
                f"@ {entry:>10,.2f}  Size: {sz:.4f}  R:R={rr:.2f}"
            )
            print(
                f"            SL: {sl:>10,.2f}  TP: {tp:>10,.2f}  "
                f"Portfolio: ${broker.equity:>10,.2f} [{len(positions)} open]\n"
            )

    # ── Summary ────────────────────────────────────────────────────────────────
    final_equity = broker.equity
    total_return = (final_equity - initial_equity) / initial_equity

    print("=" * 70)
    print("  PORTFOLIO SUMMARY")
    print("=" * 70)
    print(f"  Total trades    : {len(trade_log)}")
    print(f"  Initial equity  : ${initial_equity:>10,.2f} USDT")
    print(f"  Final equity    : ${final_equity:>10,.2f} USDT")
    print(f"  Total return    : {total_return:>+.2%}")

    if equity_log:
        eq = pd.Series(equity_log)
        peak = eq.cummax()
        dd = ((eq - peak) / peak).min()
        print(f"  Max drawdown    : {dd:.2%}")

    if trade_log:
        tdf = pd.DataFrame(trade_log)
        print("\n  Per-symbol breakdown:")
        for sym, grp in tdf.groupby("sym"):
            wins = (grp["pnl"] > 0).sum()
            n = len(grp)
            ret = grp["pnl"].sum()
            sym_sh = sym.split("/")[0]
            print(f"    {sym_sh:3s}: {n:3d} trades  win={wins/n:.0%}  " f"PnL={ret:>+8.2f} USDT")

        from collections import Counter

        reasons = Counter(t["reason"] for t in trade_log)
        print(f"\n  Exit breakdown  : {dict(reasons)}")

    print("=" * 70)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=60)
    ap.add_argument("--equity", type=float, default=10_000)
    args = ap.parse_args()
    run_multi(days=args.days, initial_equity=args.equity)
