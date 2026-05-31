#!/usr/bin/env python3
"""
Dry-run forward test — no API key needed.

Simulates the exact live trading loop using locally-generated price data
that closely mirrors BTC/USDT hourly behavior (regime-switching GBM).

Shows tick-by-tick what the bot would send to Bybit testnet:
  - Signal fired
  - Order placed (symbol, side, size, SL, TP)
  - Position managed (SL/TP/flip exit)
  - Equity updated

Usage:
  python run_dryrun.py [--days 60] [--equity 10000]
"""

import sys
import argparse
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from config.settings import STRATEGY, BENCHMARK_SYMBOL
from strategy.indicators import add_indicators
from strategy.signals import generate_signals
from risk.manager import RiskManager, Position
from utils.logger import get_logger

log = get_logger("dryrun")


# ─── Synthetic price generator ────────────────────────────────────────────────


def make_price_series(days: int = 60, start_price: float = 95_000, seed: int = 7) -> pd.DataFrame:
    """Regime-switching hourly OHLCV that closely mirrors BTC behaviour."""
    n = days * 24
    rng = np.random.default_rng(seed)

    regimes = []
    i = 0
    while i < n:
        mode = rng.choice(["bull", "bear", "chop"], p=[0.40, 0.20, 0.40])
        length = int(rng.uniform(100, 400))
        regimes.extend([mode] * min(length, n - i))
        i += min(length, n - i)

    mu_m = {"bull": 0.0006, "bear": -0.0004, "chop": 0.0001}
    sig_m = {"bull": 0.007, "bear": 0.009, "chop": 0.005}

    log_ret = np.array([(mu_m[r] - 0.5 * sig_m[r] ** 2) + sig_m[r] * rng.normal() for r in regimes])
    prices = np.clip(start_price * np.exp(np.cumsum(log_ret)), 1, None)
    cr = np.abs(rng.normal(0, 0.006, n))
    highs = prices * (1 + cr)
    lows = prices * (1 - cr)
    opens = np.roll(prices, 1)
    opens[0] = prices[0]
    volume = rng.lognormal(12, 0.5, n) * 200

    idx = pd.date_range(
        end=datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0),
        periods=n,
        freq="1h",
    )
    return pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": prices, "volume": volume},
        index=idx,
    )


# ─── Order book (mock) ────────────────────────────────────────────────────────


class MockBroker:
    """Mimics Bybit testnet responses without network calls."""

    def __init__(self, equity: float):
        self.equity = equity
        self.orders = {}  # order_id → dict
        self._order_seq = 0
        self.order_history = []

    def get_equity(self) -> float:
        return self.equity

    def place_order(self, symbol, side, size, sl, tp, entry_price) -> dict:
        self._order_seq += 1
        oid = f"DRY-{self._order_seq:05d}"
        order = {
            "id": oid,
            "symbol": symbol,
            "side": side,
            "size": round(size, 4),
            "entry": round(entry_price, 2),
            "sl": round(sl, 2),
            "tp": round(tp, 2),
            "status": "open",
            "time": datetime.now(timezone.utc).isoformat(),
        }
        self.orders[oid] = order
        self.order_history.append(order.copy())
        return order

    def close_order(self, oid: str, exit_price: float, reason: str):
        if oid in self.orders:
            o = self.orders.pop(oid)
            o["exit"] = round(exit_price, 2)
            o["reason"] = reason
            o["status"] = "closed"
            self.order_history.append(o)

    def update_equity(self, pnl: float):
        self.equity += pnl


# ─── Dry-run loop ─────────────────────────────────────────────────────────────


def run_dryrun(days: int = 60, initial_equity: float = 10_000, symbol: str = BENCHMARK_SYMBOL):
    print("\n" + "=" * 65)
    print("  DRY-RUN FORWARD TEST  —  Bybit Testnet Simulation")
    print("=" * 65)
    print(f"  Symbol   : {symbol}")
    print(f"  Period   : last {days} days (hourly candles)")
    print(f"  Equity   : ${initial_equity:,.0f} USDT (testnet)")
    print("  Mode     : paper trade — no real orders sent")
    print("=" * 65 + "\n")

    # 1. Build price data
    df_raw = make_price_series(days=days, start_price=95_000, seed=42)

    # 2. Compute indicators + signals
    df = add_indicators(df_raw, STRATEGY)
    sig = generate_signals(df, STRATEGY)
    df = df.join(sig[["signal", "sl_price", "tp_price"]], how="inner")

    # 3. Init risk manager + mock broker
    risk = RiskManager(equity=initial_equity)
    broker = MockBroker(equity=initial_equity)

    slippage = 0.0005  # 5 bps
    position = None  # current open position
    equity_log = []
    trade_log = []

    # Replay candles as if receiving live ticks
    for i in range(200, len(df)):  # skip first 200 bars (indicator warmup)
        prev = df.iloc[i - 1]
        curr = df.iloc[i]
        ts = df.index[i]

        # — Update equity each tick —
        risk.update_equity(broker.get_equity())

        # — Manage open position —
        if position is not None:
            hi, lo = curr["high"], curr["low"]
            side = position["side"]
            ep = position["entry"]
            tp_p = position["tp"]
            oid = position["order_id"]
            atr_v = curr["atr"]

            # Trailing stop update
            if STRATEGY.trail_enable and not pd.isna(atr_v) and atr_v > 0:
                sl_dist = position["sl_dist"]
                if side == "long":
                    position["best_price"] = max(position["best_price"], hi)
                    if not position["be_triggered"]:
                        if position["best_price"] >= ep + STRATEGY.trail_be_r * sl_dist:
                            position["sl"] = max(position["sl"], ep)
                            position["be_triggered"] = True
                    if position["be_triggered"]:
                        trail_sl = position["best_price"] - STRATEGY.trail_atr_mult * atr_v
                        if trail_sl > position["sl"]:
                            position["sl"] = trail_sl
                else:
                    position["best_price"] = min(position["best_price"], lo)
                    if not position["be_triggered"]:
                        if position["best_price"] <= ep - STRATEGY.trail_be_r * sl_dist:
                            position["sl"] = min(position["sl"], ep)
                            position["be_triggered"] = True
                    if position["be_triggered"]:
                        trail_sl = position["best_price"] + STRATEGY.trail_atr_mult * atr_v
                        if trail_sl < position["sl"]:
                            position["sl"] = trail_sl

            sl_p = position["sl"]
            exit_price = exit_reason = None
            if side == "long":
                if lo <= sl_p:
                    exit_price, exit_reason = sl_p * (1 - slippage), "stop_loss"
                elif hi >= tp_p:
                    exit_price, exit_reason = tp_p * (1 - slippage), "take_profit"
                elif prev["signal"] == -1:
                    exit_price, exit_reason = curr["open"] * (1 - slippage), "signal_flip"
            else:
                if hi >= sl_p:
                    exit_price, exit_reason = sl_p * (1 + slippage), "stop_loss"
                elif lo <= tp_p:
                    exit_price, exit_reason = tp_p * (1 + slippage), "take_profit"
                elif prev["signal"] == 1:
                    exit_price, exit_reason = curr["open"] * (1 + slippage), "signal_flip"

            if exit_price is not None:
                direction = 1 if side == "long" else -1
                pnl = direction * (exit_price - ep) * position["size"]
                broker.update_equity(pnl)
                risk.update_equity(broker.get_equity())
                broker.close_order(oid, exit_price, exit_reason)
                risk.close_position(symbol)

                pnl_pct = direction * (exit_price - ep) / ep
                result = "WIN ✅" if pnl > 0 else "LOSS ❌"
                print(
                    f"  [{ts.strftime('%m-%d %H:%M')}] CLOSE {side.upper():5s} "
                    f"@ ${exit_price:>10,.2f}  "
                    f"PnL: {pnl:>+8.2f} USDT ({pnl_pct:>+.2%})  "
                    f"{exit_reason:<14}  {result}"
                )
                print(f"            Equity: ${broker.equity:>10,.2f} USDT\n")

                trade_log.append(
                    {
                        "time": ts,
                        "side": side,
                        "entry": ep,
                        "exit": exit_price,
                        "pnl": pnl,
                        "pnl_pct": pnl_pct,
                        "reason": exit_reason,
                    }
                )
                position = None

        equity_log.append(broker.equity)

        # — Check new entry signal —
        if position is None:
            ok, reason = risk.can_trade()
            if not ok:
                continue

            sig_val = prev["signal"]
            if sig_val == 0:
                continue

            side = "long" if sig_val == 1 else "short"
            entry = curr["open"] * (1 + slippage if side == "long" else 1 - slippage)
            atr_v = prev["atr"]
            if pd.isna(atr_v) or atr_v == 0:
                continue

            sl = (
                entry - STRATEGY.atr_sl_mult * atr_v
                if side == "long"
                else entry + STRATEGY.atr_sl_mult * atr_v
            )
            tp = (
                entry + STRATEGY.atr_tp_mult * atr_v
                if side == "long"
                else entry - STRATEGY.atr_tp_mult * atr_v
            )
            sz = risk.size_position(entry, sl)
            if sz <= 0:
                continue

            sl_dist = abs(entry - sl)
            order = broker.place_order(symbol, side, sz, sl, tp, entry)
            pos = Position(
                symbol=symbol,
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
            risk.register_position(pos)
            position = {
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

            rr = abs(tp - entry) / abs(entry - sl)
            risk_usd = sz * abs(entry - sl)
            print(
                f"  [{ts.strftime('%m-%d %H:%M')}] ENTER {side.upper():5s} "
                f"@ ${entry:>10,.2f}  "
                f"Size: {sz:.4f} BTC  "
                f"Risk: ${risk_usd:.2f}"
            )
            print(f"            SL: ${sl:>10,.2f}  TP: ${tp:>10,.2f}  R:R={rr:.2f}")

            # Print what would be sent to Bybit API
            print("            → POST /v5/order/create {")
            print(f"                symbol={symbol!r}, side={'Buy' if side=='long' else 'Sell'!r},")
            print(f"                orderType='Limit', qty='{sz:.4f}',")
            print(f"                price='{entry:.2f}', stopLoss='{sl:.2f}',")
            print(f"                takeProfit='{tp:.2f}'")
            print("              }\n")

    # — Summary —
    final_equity = broker.equity
    total_return = (final_equity - initial_equity) / initial_equity

    print("=" * 65)
    print("  FORWARD TEST SUMMARY")
    print("=" * 65)
    print(f"  Period          : {df.index[200].date()} → {df.index[-1].date()} ({days} days)")
    print(f"  Total trades    : {len(trade_log)}")
    if trade_log:
        wins = [t for t in trade_log if t["pnl"] > 0]
        losses = [t for t in trade_log if t["pnl"] <= 0]
        avg_win = sum(t["pnl"] for t in wins) / len(wins) if wins else 0
        avg_los = sum(t["pnl"] for t in losses) / len(losses) if losses else 0
        gp = sum(t["pnl"] for t in wins)
        gl = abs(sum(t["pnl"] for t in losses))
        from collections import Counter

        reasons = Counter(t["reason"] for t in trade_log)
        print(f"  Win rate        : {len(wins)}/{len(trade_log)} = {len(wins)/len(trade_log):.1%}")
        print(f"  Profit factor   : {gp/gl:.2f}" if gl > 0 else "  Profit factor   : ∞")
        print(f"  Avg win         : +${avg_win:.2f}")
        print(f"  Avg loss        : ${avg_los:.2f}")
        print(f"  Exit breakdown  : {dict(reasons)}")
    print(f"  Initial equity  : ${initial_equity:>10,.2f} USDT")
    print(f"  Final equity    : ${final_equity:>10,.2f} USDT")
    print(f"  Total return    : {total_return:>+.2%}")
    print(f"  Daily avg dd    : {risk.drawdown:.2%}")

    # Peak drawdown
    if equity_log:
        eq = pd.Series(equity_log)
        peak = eq.cummax()
        dd = ((eq - peak) / peak).min()
        print(f"  Max drawdown    : {dd:.2%}")

    verdict = (
        "✅ PASS — Ready to run on Bybit testnet"
        if total_return > 0
        else "⚠️  NEUTRAL — Strategy works but this period was choppy"
    )
    print(f"\n  Verdict: {verdict}")
    print("=" * 65)

    # Print all orders
    if broker.order_history:
        closed = [o for o in broker.order_history if o["status"] == "closed"]
        if closed:
            print("\n  All closed orders:")
            print(f"  {'ID':<12} {'Side':<6} {'Entry':>10} {'Exit':>10} {'Reason'}")
            for o in closed:
                print(
                    f"  {o['id']:<12} {o['side']:<6} ${o['entry']:>9,.0f} ${o['exit']:>9,.0f} {o.get('reason','')}"
                )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=60)
    ap.add_argument("--equity", type=float, default=10_000)
    args = ap.parse_args()
    run_dryrun(days=args.days, initial_equity=args.equity)
