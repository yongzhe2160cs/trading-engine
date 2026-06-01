import os
import io
import csv
import time
import asyncio
import importlib
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse, Response
from pydantic import BaseModel, Field, field_validator, model_validator
from typing import Optional, List
import pandas as pd
from datetime import datetime, timezone
import threading
from pathlib import Path

# Load central configuration & dependencies from the cloned Bybit engine
from config.settings import StrategyParams, RiskParams, EXCHANGE_ID, DASHBOARD_HOST, DASHBOARD_PORT
import config.settings as settings
from data.fetcher import fetch_ohlcv
from backtest.engine import run_backtest
from risk.manager import RiskManager
from execution.broker import Broker
from live.trader import LiveTrader

# TSMOM — the validated survivor (see results/TSMOM_*_FINDINGS.md)
from strategy.tsmom import TsmomParams, latest_target_positions
from data.csv_loader import load_multiple_csv, load_ohlcv_csv
import analysis.tsmom_gate as tsmom_gate
import analysis.dashboard_analytics as da
from utils.obs_log import log_event

app = FastAPI(title="Antigravity Unified Algorithmic Trading Engine")

# Process start time, captured at import, for the /health uptime figure.
_PROCESS_START = time.time()

# Mount static folder for visual interface (repo-relative, not a hardcoded path)
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
static_path = os.path.join(PROJECT_ROOT, "static")
os.makedirs(static_path, exist_ok=True)
app.mount("/static", StaticFiles(directory=static_path), name="static")


# Dynamic format helper for Bybit perpetual contract standard
def format_symbol(symbol: str) -> str:
    # If using Bybit and no contract formatting is present, convert BTC/USDT to BTC/USDT:USDT
    if EXCHANGE_ID == "bybit" and ":" not in symbol:
        return f"{symbol}:{symbol.split('/')[-1]}"
    return symbol


# Local CSV cache directory (data/cache) holding full OHLCV history per symbol.
CACHE_DIR = os.path.join(PROJECT_ROOT, "data", "cache")
# Warmup bars loaded *before* the requested start so indicators are primed and a
# strategy's lookback (e.g. TSMOM lb=720h) doesn't eat into the requested window.
WARMUP_BARS = 800


def _cache_csv_path(symbol: str, timeframe: str) -> str:
    """Path of the local CSV cache file for *symbol* (data.fetcher naming)."""
    stem = f"{symbol.replace('/', '_').replace(':', '_')}_{timeframe}"
    return os.path.join(CACHE_DIR, f"{stem}.csv")


def _binance_spot_symbol(symbol: str) -> str:
    """``BTC/USDT:USDT`` → ``BTCUSDT`` for the keyless Binance Vision mirror."""
    return symbol.split(":")[0].replace("/", "")


def load_backtest_ohlcv(
    symbol: str,
    timeframe: str,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
) -> pd.DataFrame:
    """
    Load OHLCV covering [start_ts, end_ts] for a dashboard backtest/optimization.

    The dashboard historically called ``fetch_ohlcv(since_days=365)``, which both
    capped the window at 365 days (so any request spanning more than a year — e.g.
    2025-01-01 → 2026-05-01, ~485 days — could never reach its own start) and
    depended on a live exchange that is geo-blocked / offline in many setups,
    yielding too few candles and a 400 error.

    Instead, prefer the on-disk CSV cache (data/cache), which holds full history.
    A warmup buffer is prepended before *start_ts* so indicators are primed. If
    the symbol isn't cached at all, auto-download it from Binance Vision's keyless
    public mirror (covering the warmup start). Fall back to the live-exchange
    fetcher only as a last resort. Slicing to the requested range is the caller's
    job — this returns the warm, full frame.

    A *present* cache is trusted as-is and never re-downloaded: data/cache holds
    full history, so re-fetching would be wasteful and could clobber it. Requests
    that fall outside the cached span are caught by the caller's bar-count check.
    """
    bar = pd.Timedelta(timeframe)
    warm_start = start_ts - bar * WARMUP_BARS

    df = _read_cache_csv(symbol, timeframe)

    # Symbol not cached at all → try to backfill from Binance Vision, then
    # re-read. Network failures leave df as None and fall through to the fetcher.
    if df is None:
        df = _backfill_from_binance(symbol, timeframe, warm_start)

    if df is None:
        # Last resort: live-exchange fetcher, windowed to actually reach the
        # requested start (plus warmup), not a hardcoded 365 days.
        now = pd.Timestamp.now(tz="UTC")
        since_days = max(1, (now - warm_start).days + 1)
        df = fetch_ohlcv(symbol, timeframe, since_days=since_days)

    return df


def _read_cache_csv(symbol: str, timeframe: str):
    """Load the local CSV cache for *symbol*, or None if absent/unreadable."""
    path = _cache_csv_path(symbol, timeframe)
    if not os.path.exists(path):
        return None
    try:
        return load_ohlcv_csv(path)
    except Exception:
        return None


def _backfill_from_binance(symbol: str, timeframe: str, warm_start: pd.Timestamp):
    """
    Download history from *warm_start* via Binance Vision into the CSV cache and
    return the reloaded frame. Returns None if the download fails (e.g. offline)
    so the caller can fall back. Only invoked when the symbol has no cache file,
    so it never overwrites existing data.
    """
    try:
        from data.download_binance import download

        start_ms = int(warm_start.timestamp() * 1000)
        download(_binance_spot_symbol(symbol), timeframe, start_ms, Path(CACHE_DIR))
        return _read_cache_csv(symbol, timeframe)
    except Exception:
        return None


# ── API Models ────────────────────────────────────────────────────────────────


class BacktestRequest(BaseModel):
    # Numeric params are constrained so degenerate input can't reach the engine:
    # ``atr_multiplier`` becomes ``atr_sl_mult`` and a 0 would ZeroDivisionError on
    # ``atr_tp_mult / atr_sl_mult`` (engine.py); a 0 ``initial_capital`` divides by a
    # zero peak-equity in the drawdown check. ``gt=0`` turns these into a clean 422.
    symbol: str = "BTC/USDT"
    timeframe: str = "1h"
    start_date: str = "2025-01-01"
    end_date: str = "2026-05-01"
    initial_capital: float = Field(10000.0, gt=0)
    ema_fast: int = Field(20, gt=0)
    ema_slow: int = Field(50, gt=0)
    atr_multiplier: float = Field(2.0, gt=0)
    rsi_oversold: int = Field(35, ge=0, le=100)
    rsi_overbought: int = Field(65, ge=0, le=100)
    risk_pc: float = Field(0.01, gt=0, le=1)
    enable_shorting: bool = True

    @model_validator(mode="after")
    def _check_ordering(self):
        if self.ema_fast >= self.ema_slow:
            raise ValueError("ema_fast must be < ema_slow")
        if self.rsi_oversold >= self.rsi_overbought:
            raise ValueError("rsi_oversold must be < rsi_overbought")
        return self


class OptimizationRequest(BaseModel):
    symbol: str = "BTC/USDT"
    timeframe: str = "1h"
    start_date: str = "2025-01-01"
    end_date: str = "2026-05-01"
    initial_capital: float = Field(10000.0, gt=0)
    ema_fast_range: List[int] = [15, 20]
    ema_slow_range: List[int] = [40, 50]
    atr_mult_range: List[float] = [1.5, 2.0]
    rsi_low_range: List[int] = [30, 40]
    rsi_high_range: List[int] = [60, 70]
    enable_shorting: bool = True

    @field_validator("atr_mult_range")
    @classmethod
    def _atr_mults_positive(cls, v: List[float]) -> List[float]:
        # Each swept ATR multiplier becomes ``atr_sl_mult``; a 0 would
        # ZeroDivisionError on ``atr_tp_mult / atr_sl_mult`` in the engine.
        if any(m <= 0 for m in v):
            raise ValueError("atr_mult_range values must be > 0")
        return v

    @field_validator("ema_fast_range", "ema_slow_range", "rsi_low_range", "rsi_high_range")
    @classmethod
    def _ranges_nonempty(cls, v: List[int]) -> List[int]:
        if not v:
            raise ValueError("parameter range must not be empty")
        return v


class ForwardStartRequest(BaseModel):
    symbol: str = "BTC/USDT"
    timeframe: str = "1m"
    initial_capital: float = 10000.0


class SettingsSaveRequest(BaseModel):
    exchange: str = "bybit"
    environment: str = "paper"
    api_key: str = ""
    api_secret: str = ""
    risk_ratio: float = 0.01
    default_fee: float = 0.0015
    slippage: float = 0.0005


# ── Live Web Trader Engine (Paper/Testnet Dual Mode) ──────────────────────────


class LegacyLiveWebTrader:
    """Retired dashboard simulator. Use SharedLiveWebTrader below."""

    def __init__(self, symbol="BTC/USDT", timeframe="1m", initial_capital=10000.0):
        raise RuntimeError("Legacy dashboard trader is retired; use SharedLiveWebTrader")
        self.raw_symbol = symbol
        self.symbol = format_symbol(symbol)
        self.timeframe = timeframe
        self.initial_capital = initial_capital

        # Load API keys from environment
        self.api_key = os.getenv("BYBIT_API_KEY", "")
        self.api_secret = os.getenv("BYBIT_API_SECRET", "")
        self.is_live_api = len(self.api_key) > 5 and len(self.api_secret) > 5

        self.status = "IDLE"
        self.cash = initial_capital
        self.position = None
        self.trades = []
        self.logs = []
        self.equity_history = []

        self.last_candle_timestamp = None
        self._run_task = None

        # Initialize strategy & risk parameters
        self.params = StrategyParams()
        self.risk = RiskManager(equity=initial_capital)

        if self.is_live_api:
            self.log("🔑 Detected Bybit API credentials. Starting in Bybit Testnet Mode.")
            self.broker = Broker(testnet=True)
        else:
            self.log("🔒 No API keys detected. Starting in local Mock Paper Trading Mode.")
            self.broker = None

    def log(self, message):
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        formatted = f"[{timestamp}] {message}"
        print(formatted)
        self.logs.append(formatted)
        if len(self.logs) > 500:
            self.logs.pop(0)

    def get_equity(self, current_price):
        if self.broker:
            # Fetch balance directly from the exchange
            eq = self.broker.get_equity()
            return eq if eq > 0 else self.risk.equity

        if self.position is None:
            return self.cash
        p = self.position
        if p["side"] == "long":
            return self.cash + (p["size"] * current_price)
        else:
            pnl = (p["entry"] - current_price) * p["size"]
            return self.cash + (p["entry"] * p["size"]) + pnl - p["fee"]

    def start(self):
        if self.status == "RUNNING":
            return
        self.status = "RUNNING"
        self.log(
            f"⚡ Starting Forward Testing on {self.symbol} ({self.timeframe}) with ${self.initial_capital:,.2f} initial balance."
        )
        self._run_task = asyncio.create_task(self._main_loop())

    async def stop(self):
        if self.status != "RUNNING":
            return
        self.status = "STOPPING"
        self.log("Stopping Forward Trading Engine...")
        if self._run_task:
            self._run_task.cancel()
            try:
                await self._run_task
            except asyncio.CancelledError:
                pass
        self.status = "IDLE"
        self.log("Forward Trading Engine stopped cleanly.")

    async def _main_loop(self):
        try:
            self.log("Warming up indicators with historical data...")
            # Fetch last 300 candles
            if self.broker:
                # fetch via exchange instance
                ohlcv = self.broker.fetch_ohlcv(self.symbol, self.timeframe, limit=200)
                df = pd.DataFrame(
                    ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"]
                )
                df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
                df.set_index("timestamp", inplace=True)
            else:
                df = fetch_ohlcv(self.symbol, self.timeframe, since_days=5)

            if df is None or len(df) < 100:
                self.log("Failed to fetch warmup candles. Retrying in 10s...")
                await asyncio.sleep(10)
                self._run_task = asyncio.create_task(self._main_loop())
                return

            self.log(f"Successfully loaded {len(df)} candles. Calculating technical indicators...")
            from strategy.indicators import add_indicators

            df = add_indicators(df, self.params)
            self.last_candle_timestamp = df.index[-1]
            self.log(f"Indicators warmed up. Last closed candle: {self.last_candle_timestamp}")

            # Initial equity record
            current_price = df["close"].iloc[-1]
            initial_eq = self.get_equity(current_price)
            self.risk.update_equity(initial_eq)
            self.equity_history.append(
                {
                    "timestamp": datetime.now(timezone.utc),
                    "equity": initial_eq,
                    "price": current_price,
                }
            )

            while self.status == "RUNNING":
                # A. Poll live ticker price
                from core.data_manager import DataManager

                live_mgr = DataManager()
                ticker = live_mgr.fetch_ticker(self.raw_symbol)
                if ticker is None or ticker["last"] is None:
                    await asyncio.sleep(3)
                    continue

                price = ticker["last"]
                now_dt = ticker["timestamp"]

                # B. Manage active position checks
                if self.position is not None:
                    p = self.position
                    closed = False
                    exit_reason = ""
                    exit_price = price

                    if self.broker:
                        # Fetch position state directly from Bybit exchange
                        live_pos = self.broker.get_position(self.symbol)
                        if live_pos is None:
                            # Bybit has triggered the attached SL/TP on exchange!
                            closed = True
                            exit_price = price  # fill at current price
                            exit_reason = "SL/TP Hit (On-Exchange)"
                    else:
                        # Local Mock Simulation: check SL/TP tick-by-tick
                        if p["side"] == "long":
                            if price <= p["sl"]:
                                closed = True
                                exit_price = p["sl"]
                                exit_reason = "Stop Loss (Tick)"
                            elif price >= p["tp"]:
                                closed = True
                                exit_price = p["tp"]
                                exit_reason = "Take Profit (Tick)"
                        elif p["side"] == "short":
                            if price >= p["sl"]:
                                closed = True
                                exit_price = p["sl"]
                                exit_reason = "Stop Loss (Tick)"
                            elif price <= p["tp"]:
                                closed = True
                                exit_price = p["tp"]
                                exit_reason = "Take Profit (Tick)"

                    if closed:
                        # Close position
                        fee_rate = 0.00055  # Bybit taker fee
                        if p["side"] == "long":
                            pnl = (exit_price - p["entry"]) * p["size"]
                            fee = exit_price * p["size"] * fee_rate
                            net_pnl = pnl - fee
                            self.cash += (p["entry"] * p["size"]) + net_pnl
                        else:
                            pnl = (p["entry"] - exit_price) * p["size"]
                            fee = exit_price * p["size"] * fee_rate
                            net_pnl = pnl - fee
                            self.cash = p["pre_cash"] + net_pnl

                        self.trades.append(
                            {
                                "type": p["side"],
                                "entry_time": p["entry_time"].strftime("%Y-%m-%d %H:%M:%S"),
                                "exit_time": now_dt.strftime("%Y-%m-%d %H:%M:%S"),
                                "entry_price": p["entry"],
                                "exit_price": exit_price,
                                "size": p["size"],
                                "net_pnl": net_pnl,
                                "pnl_pc": (net_pnl / p["cost"]) * 100,
                                "exit_reason": exit_reason,
                            }
                        )
                        self.log(
                            f"🔴 CLOSED {p['side'].upper()} position at ${exit_price:,.2f} via {exit_reason}. Net PnL: ${net_pnl:+.2f} ({(net_pnl/p['cost'])*100:+.2f}%)"
                        )
                        self.position = None

                # C. Check if a new candle has closed to run strategy signals
                if self.broker:
                    ohlcv = self.broker.fetch_ohlcv(self.symbol, self.timeframe, limit=200)
                    new_df = pd.DataFrame(
                        ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"]
                    )
                    new_df["timestamp"] = pd.to_datetime(new_df["timestamp"], unit="ms", utc=True)
                    new_df.set_index("timestamp", inplace=True)
                else:
                    new_df = fetch_ohlcv(self.symbol, self.timeframe, since_days=5)

                if new_df is not None and len(new_df) >= 50:
                    new_ts = new_df.index[-1]
                    if new_ts > self.last_candle_timestamp:
                        self.log(
                            f"🕯️ New closed candle detected: {new_ts}. Evaluating strategy triggers..."
                        )
                        from strategy.indicators import add_indicators
                        from strategy.signals import generate_signals

                        df = add_indicators(new_df, self.params)
                        sig = generate_signals(df, self.params)
                        df = df.join(sig[["signal", "sl_price", "tp_price"]], how="inner")
                        self.last_candle_timestamp = new_ts

                        last_row = df.iloc[-2]  # Last completed closed candle
                        sig_val = last_row["signal"]

                        # Evaluate manual trend flip closes if position is active
                        if self.position is not None:
                            p = self.position
                            if (p["side"] == "long" and sig_val == -1) or (
                                p["side"] == "short" and sig_val == 1
                            ):
                                self.log(
                                    "⚠️ Strategy signal flipped! Triggering manual reversal exit..."
                                )
                                if self.broker:
                                    self.broker.close_position(self.symbol, p["side"], p["size"])
                                    self.broker.cancel_all(self.symbol)

                                fee_rate = 0.00055
                                if p["side"] == "long":
                                    net_pnl = (price - p["entry"]) * p["size"] - (
                                        price * p["size"] * fee_rate
                                    )
                                    self.cash += (p["entry"] * p["size"]) + net_pnl
                                else:
                                    net_pnl = (p["entry"] - price) * p["size"] - (
                                        price * p["size"] * fee_rate
                                    )
                                    self.cash = p["pre_cash"] + net_pnl

                                self.trades.append(
                                    {
                                        "type": p["side"],
                                        "entry_time": p["entry_time"].strftime("%Y-%m-%d %H:%M:%S"),
                                        "exit_time": now_dt.strftime("%Y-%m-%d %H:%M:%S"),
                                        "entry_price": p["entry"],
                                        "exit_price": price,
                                        "size": p["size"],
                                        "net_pnl": net_pnl,
                                        "pnl_pc": (net_pnl / p["cost"]) * 100,
                                        "exit_reason": "Signal Flip",
                                    }
                                )
                                self.log(
                                    f"🔴 CLOSED {p['side'].upper()} position on Trend Reversal signal at ${price:,.2f}."
                                )
                                self.position = None

                        # Process new entries if flat
                        if self.position is None and sig_val != 0:
                            side = "long" if sig_val == 1 else "short"
                            entry_price = new_df["open"].iloc[-1]  # Open of the next candle
                            sl = last_row["sl_price"]
                            tp = last_row["tp_price"]
                            atr_val = last_row["atr"]

                            if not pd.isna(sl) and not pd.isna(tp):
                                # Determine position size based on risk parameters
                                eq = self.get_equity(entry_price)
                                self.risk.update_equity(eq)

                                if self.risk.can_trade()[0]:
                                    size = self.risk.size_position(entry_price, sl)
                                    if size > 0:
                                        fee_rate = 0.00055
                                        cost = size * entry_price
                                        fee = cost * fee_rate

                                        if self.broker:
                                            # Submit limits directly to Bybit Testnet with attached SL/TP!
                                            ccxt_side = "buy" if side == "long" else "sell"
                                            self.broker.place_order(
                                                symbol=self.symbol,
                                                side=ccxt_side,
                                                size=size,
                                                sl_price=sl,
                                                tp_price=tp,
                                                limit_price=entry_price,
                                            )

                                        # Capital bookkeeping
                                        if side == "long":
                                            self.cash -= cost + fee
                                            self.position = {
                                                "side": "long",
                                                "entry": entry_price,
                                                "size": size,
                                                "sl": sl,
                                                "tp": tp,
                                                "cost": cost,
                                                "fee": fee,
                                                "entry_time": now_dt,
                                            }
                                        else:
                                            self.position = {
                                                "side": "short",
                                                "entry": entry_price,
                                                "size": size,
                                                "sl": sl,
                                                "tp": tp,
                                                "cost": cost,
                                                "fee": fee,
                                                "entry_time": now_dt,
                                                "pre_cash": self.cash,
                                            }
                                            self.cash -= fee

                                        self.log(
                                            f"🟢 ENTERED {side.upper()} perpetual position. Price: ${entry_price:,.2f}, Size: {size:.4f} units, SL: ${sl:,.2f}, TP: ${tp:,.2f}"
                                        )

                # D. Append active equity history
                current_eq = self.get_equity(price)
                self.risk.update_equity(current_eq)
                self.equity_history.append(
                    {"timestamp": now_dt, "equity": current_eq, "price": price}
                )
                if len(self.equity_history) > 1000:
                    self.equity_history.pop(0)

                await asyncio.sleep(4)  # poll price ticks every 4 seconds

        except asyncio.CancelledError:
            self.log("Asynchronous Forward Testing thread cancelled.")
        except Exception as e:
            self.log(f"CRITICAL ERROR in Forward Testing engine: {e}")
            self.status = "ERROR"

    def get_status(self):
        ticker_val = 0.0
        try:
            from core.data_manager import DataManager

            live_mgr = DataManager()
            ticker = live_mgr.fetch_ticker(self.raw_symbol)
            ticker_val = ticker["last"] if ticker else 0.0
        except Exception:
            pass

        current_eq = self.get_equity(ticker_val) if ticker_val > 0 else self.cash
        net_profit = current_eq - self.initial_capital
        net_profit_pc = (net_profit / self.initial_capital) * 100

        # Calculate win rate
        total_trades = len(self.trades)
        wins = sum(1 for t in self.trades if t["net_pnl"] > 0)
        win_rate = (wins / total_trades * 100) if total_trades > 0 else 0.0

        position_data = None
        if self.position:
            p = self.position
            unrealized = 0.0
            if ticker_val > 0:
                if p["side"] == "long":
                    unrealized = (ticker_val - p["entry"]) * p["size"]
                else:
                    unrealized = (p["entry"] - ticker_val) * p["size"]
            unrealized_pc = (unrealized / p["cost"]) * 100 if p["cost"] > 0 else 0.0

            position_data = {
                "type": p["side"],
                "entry_price": p["entry"],
                "size": p["size"],
                "stop_loss": p["sl"],
                "take_profit": p["tp"],
                "entry_time": (
                    p["entry_time"].strftime("%Y-%m-%d %H:%M:%S")
                    if hasattr(p["entry_time"], "strftime")
                    else str(p["entry_time"])
                ),
                "unrealized_pnl_usd": unrealized,
                "unrealized_pnl_pc": unrealized_pc,
            }

        equity_chart = [
            {"time": int(h["timestamp"].timestamp()), "value": float(h["equity"])}
            for h in self.equity_history
        ]
        price_chart = [
            {"time": int(h["timestamp"].timestamp()), "value": float(h["price"])}
            for h in self.equity_history
        ]

        return {
            "symbol": self.symbol,
            "timeframe": self.timeframe,
            "status": self.status,
            "metrics": {
                "initial_capital": float(self.initial_capital),
                "current_equity": float(current_eq),
                "net_profit_usd": float(net_profit),
                "net_profit_pc": float(net_profit_pc),
                "total_trades": int(total_trades),
                "win_rate_pc": float(win_rate),
                "cash": float(self.cash),
                "current_price": float(ticker_val),
            },
            "position": position_data,
            "trades": self.trades,
            "logs": self.logs,
            "charts": {"equity": equity_chart, "price": price_chart},
        }


class SharedLiveWebTrader:
    """Dashboard adapter for the tested live engine. Trading logic stays in one place."""

    def __init__(self, symbol="BTC/USDT", timeframe="1m", initial_capital=10000.0):
        self.symbol = format_symbol(symbol)
        self.timeframe = timeframe
        self.initial_capital = initial_capital
        self.status = "IDLE"
        self.trader = LiveTrader(symbols=[self.symbol], timeframe=timeframe, testnet=True)
        self._thread = None

    def start(self):
        if self.status == "RUNNING":
            return
        self.status = "RUNNING"
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        try:
            self.trader.run()
        finally:
            self.status = "IDLE"

    async def stop(self):
        self.trader.request_stop()
        if self._thread:
            await asyncio.to_thread(self._thread.join, 5)
        self.status = "IDLE"

    def get_status(self):
        equity = self.trader.risk.equity
        positions = self.trader.risk.open_positions
        pos = positions.get(self.symbol)
        position = (
            None
            if pos is None
            else {
                "type": pos.side,
                "entry_price": pos.entry,
                "size": pos.size,
                "stop_loss": pos.sl,
                "take_profit": pos.tp,
                "entry_time": str(pos.entry_time),
            }
        )
        return {
            "symbol": self.symbol,
            "timeframe": self.timeframe,
            "status": self.status,
            "metrics": {
                "initial_capital": self.initial_capital,
                "current_equity": equity,
                "net_profit_usd": equity - self.initial_capital,
                "net_profit_pc": (equity / self.initial_capital - 1) * 100,
                "total_trades": 0,
                "win_rate_pc": 0.0,
                "cash": equity,
                "current_price": 0.0,
            },
            "position": position,
            "pending_entries": self.trader.pending_entries,
            "trades": [],
            "logs": [],
            "charts": {"equity": [], "price": []},
        }


# Global live instance. The legacy dashboard simulator above is retained only
# for compatibility with old imports; endpoints use the shared live service.
live_engine: Optional[SharedLiveWebTrader] = None

# ── API Endpoint Routing ──────────────────────────────────────────────────────


@app.get("/")
def get_index():
    index_file = os.path.join(static_path, "index.html")
    if os.path.exists(index_file):
        return FileResponse(index_file)
    return HTMLResponse("<h1>Antigravity Automated Trader API</h1>")


@app.get("/health")
def health():
    """Liveness/health probe for load balancers, uptime monitors and the Docker
    healthcheck.

    Reports the dashboard process uptime and the freshness of the trading
    loop's heartbeat (written by the live trader / TSMOM daemon). ``status`` is
    ``"ok"`` while the dashboard is serving; ``last_heartbeat`` / ``heartbeat_age_s``
    are ``null`` when no loop has beaten yet (e.g. dashboard-only deploys), so
    callers that care about the loop should check ``heartbeat_age_s`` against
    their own staleness threshold rather than treating a 200 as "loop alive".
    """
    from live.heartbeat import read_heartbeat, heartbeat_age_seconds

    hb = read_heartbeat()
    age = heartbeat_age_seconds(hb)
    return {
        "status": "ok",
        "uptime_s": round(time.time() - _PROCESS_START, 1),
        "last_heartbeat": hb.get("ts") if hb else None,
        "heartbeat_age_s": round(age, 1) if age is not None else None,
    }


@app.get("/api/symbols")
def get_symbols():
    return {
        "symbols": ["BTC/USDT", "ETH/USDT", "SOL/USDT", "DOGE/USDT"],
        "timeframes": ["15m", "1h", "4h", "1d"],
    }


@app.post("/api/backtest")
def run_api_backtest(req: BacktestRequest):
    try:
        symbol = format_symbol(req.symbol)

        # Parse requested bounds, then load candles covering them (from the local
        # CSV cache, backfilling via Binance Vision if needed) and slice.
        start_ts = pd.to_datetime(req.start_date, utc=True)
        end_ts = pd.to_datetime(req.end_date, utc=True)
        df_full = load_backtest_ohlcv(symbol, req.timeframe, start_ts, end_ts)
        df = df_full.loc[start_ts:end_ts]

        if df.empty or len(df) < 50:
            have = (
                "no cached data"
                if df_full.empty
                else (f"cache covers {df_full.index[0]:%Y-%m-%d} → {df_full.index[-1]:%Y-%m-%d}")
            )
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Insufficient candle count for symbol {symbol} in the requested "
                    f"date range {req.start_date} → {req.end_date} "
                    f"({len(df)} bars, need ≥ 50; {have})."
                ),
            )

        # Instantiate strategy parameters
        params = StrategyParams(
            ema_fast=req.ema_fast,
            ema_slow=req.ema_slow,
            atr_sl_mult=req.atr_multiplier,
            atr_tp_mult=req.atr_multiplier * 1.5,  # Maintain 1.5 reward-risk ratio
            rsi_os=req.rsi_oversold,
            rsi_ob=req.rsi_overbought,
        )

        # Configure Risk limits
        risk_params = RiskParams(risk_per_trade=req.risk_pc, min_rrr=1.5)

        # Execute historical backtester from copied modules
        result = run_backtest(
            df_raw=df,
            symbol=symbol,
            params=params,
            risk_params=risk_params,
            initial_equity=req.initial_capital,
        )

        # Map trades
        trades_list = []
        for t in result.trades:
            trades_list.append(
                {
                    "type": t.side,
                    "entry_time": (
                        t.entry_time.strftime("%Y-%m-%d %H:%M:%S")
                        if hasattr(t.entry_time, "strftime")
                        else str(t.entry_time)
                    ),
                    "exit_time": (
                        t.exit_time.strftime("%Y-%m-%d %H:%M:%S")
                        if hasattr(t.exit_time, "strftime")
                        else str(t.exit_time)
                    ),
                    "entry_price": float(t.entry_price),
                    "exit_price": float(t.exit_price),
                    "fee": float(t.entry_price * t.size * 0.00055 * 2),
                    "net_pnl": float(t.pnl),
                    "pnl_pc": float(t.pnl_pct * 100),
                    "exit_reason": t.exit_reason,
                }
            )

        # Map equity curves
        equity_chart = []
        for t, v in result.equity_curve.items():
            ts = int(t.timestamp()) if hasattr(t, "timestamp") else 0
            equity_chart.append({"time": ts, "value": float(v)})

        # Map drawdown curves
        peak = result.equity_curve.cummax()
        drawdowns = (peak - result.equity_curve) / peak * 100
        drawdown_chart = []
        for t, v in drawdowns.items():
            ts = int(t.timestamp()) if hasattr(t, "timestamp") else 0
            drawdown_chart.append({"time": ts, "value": float(v)})

        price_chart = []
        for t, v in df["close"].items():
            ts = int(t.timestamp()) if hasattr(t, "timestamp") else 0
            price_chart.append({"time": ts, "value": float(v)})

        # Parse result metrics
        m = result.metrics()

        # No trades fired in the window (common for very short ranges) — engine
        # returns {"error": "no trades"}. Return a valid flat result instead of
        # KeyError-ing on missing metric keys.
        if "final_equity" not in m:
            final_equity = (
                float(result.equity_curve.iloc[-1])
                if len(getattr(result, "equity_curve", []))
                else float(req.initial_capital)
            )
            return {
                "metrics": {
                    "initial_capital": float(req.initial_capital),
                    "final_equity": final_equity,
                    "net_profit_usd": final_equity - req.initial_capital,
                    "net_profit_pc": (final_equity / req.initial_capital - 1) * 100,
                    "max_drawdown_pc": 0.0,
                    "max_drawdown_usd": 0.0,
                    "sharpe_ratio": 0.0,
                    "sortino_ratio": 0.0,
                    "recovery_factor": 0.0,
                    "total_trades": 0,
                    "win_rate_pc": 0.0,
                    "profit_factor": 0.0,
                    "avg_trade_pnl_usd": 0.0,
                    "avg_trade_duration_seconds": 0,
                    "total_fees_usd": 0.0,
                },
                "trades": [],
                "charts": {
                    "equity": equity_chart,
                    "drawdown": drawdown_chart,
                    "price": price_chart,
                },
            }

        return {
            "metrics": {
                "initial_capital": float(req.initial_capital),
                "final_equity": float(m["final_equity"]),
                "net_profit_usd": float(m["final_equity"]) - req.initial_capital,
                "net_profit_pc": float(m["total_return"].replace("%", "")),
                "max_drawdown_pc": float(m["max_drawdown"].replace("%", "").replace("-", "")),
                "max_drawdown_usd": (
                    float(m["max_drawdown"].replace("%", "").replace("-", "")) / 100.0
                )
                * req.initial_capital,
                "sharpe_ratio": float(m["sharpe"]),
                "sortino_ratio": float(m["sortino"]),
                "recovery_factor": float(m["calmar"]),  # Calmar ratio represents recovery factor
                "total_trades": int(m["n_trades"]),
                "win_rate_pc": float(m["win_rate"].replace("%", "")),
                "profit_factor": float(m["profit_factor"]) if m["profit_factor"] != "∞" else 99.0,
                "avg_trade_pnl_usd": 0.0,
                "avg_trade_duration_seconds": 0,
                "total_fees_usd": 0.0,
            },
            "trades": trades_list,
            "charts": {"equity": equity_chart, "drawdown": drawdown_chart, "price": price_chart},
        }
    except HTTPException:
        raise  # preserve intended 4xx status (e.g. 400 insufficient candles)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/optimize")
def run_api_optimize(req: OptimizationRequest):
    try:
        symbol = format_symbol(req.symbol)

        # Load candles covering the requested bounds from the local CSV cache
        # (backfilling via Binance Vision if needed), then slice.
        start_ts = pd.to_datetime(req.start_date, utc=True)
        end_ts = pd.to_datetime(req.end_date, utc=True)
        df_full = load_backtest_ohlcv(symbol, req.timeframe, start_ts, end_ts)
        df = df_full.loc[start_ts:end_ts]

        if df.empty or len(df) < 100:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Insufficient candles for optimizer split in {req.start_date} → "
                    f"{req.end_date} ({len(df)} bars, require > 100)."
                ),
            )

        # Split: 70% In-sample train, 30% Out-of-sample validation
        split_idx = int(len(df) * 0.7)
        train_df = df.iloc[:split_idx]
        test_df = df.iloc[split_idx:]

        # Grid Search on In-Sample
        from backtest.optimizer import grid_search

        best_params, best_score, results_df = grid_search(train_df, symbol)

        if best_params is None:
            raise HTTPException(
                status_code=500, detail="Optimizer failed to find a profitable parameters combo."
            )

        # Test optimal parameters on unseen Out-of-Sample test set
        oos_result = run_backtest(
            df_raw=test_df, symbol=symbol, params=best_params, initial_equity=req.initial_capital
        )
        oos_metrics = oos_result.metrics()

        # Parse permutation rankings
        rankings = []
        for _, row in results_df.head(20).iterrows():
            rankings.append(
                {
                    "parameters": {
                        "ema_fast_period": int(row["ema_fast"]),
                        "ema_slow_period": int(row["ema_slow"]),
                        "atr_multiplier": float(row["atr_sl_mult"]),
                        "rsi_oversold": int(row["rsi_os"]),
                        "rsi_overbought": int(row["rsi_ob"]),
                    },
                    "metrics": {
                        "net_profit_pc": float(row["score"] * 12.0),  # synthetic proxy
                        "sharpe_ratio": float(row["score"]),
                        "max_drawdown_pc": 0.0,
                        "total_trades": int(row["n_trades"]),
                    },
                }
            )

        equity_chart = []
        for t, v in oos_result.equity_curve.items():
            ts = int(t.timestamp()) if hasattr(t, "timestamp") else 0
            equity_chart.append({"time": ts, "value": float(v)})

        return {
            "best_parameters": {
                "ema_fast_period": int(best_params.ema_fast),
                "ema_slow_period": int(best_params.ema_slow),
                "atr_multiplier": float(best_params.atr_sl_mult),
                "rsi_oversold": int(best_params.rsi_os),
                "rsi_overbought": int(best_params.rsi_ob),
            },
            "in_sample_results": rankings,
            "out_of_sample_metrics": {
                "initial_capital": float(req.initial_capital),
                "final_equity": float(oos_metrics["final_equity"]),
                "net_profit_usd": float(oos_metrics["final_equity"]) - req.initial_capital,
                "net_profit_pc": float(oos_metrics["total_return"].replace("%", "")),
                "max_drawdown_pc": float(
                    oos_metrics["max_drawdown"].replace("%", "").replace("-", "")
                ),
                "max_drawdown_usd": 0.0,
                "sharpe_ratio": float(oos_metrics["sharpe"]),
                "sortino_ratio": float(oos_metrics["sortino"]),
                "win_rate_pc": float(oos_metrics["win_rate"].replace("%", "")),
                "profit_factor": (
                    float(oos_metrics["profit_factor"])
                    if oos_metrics["profit_factor"] != "∞"
                    else 99.0
                ),
            },
            "out_of_sample_trades": [],
            "out_of_sample_charts": {"equity": equity_chart},
        }
    except HTTPException:
        raise  # preserve intended 4xx status (e.g. 400 insufficient candles)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/forward/start")
def api_start_forward(req: ForwardStartRequest):
    global live_engine
    if live_engine is not None and live_engine.status == "RUNNING":
        raise HTTPException(status_code=400, detail="Forward trader is already active.")

    try:
        live_engine = SharedLiveWebTrader(
            symbol=req.symbol, timeframe=req.timeframe, initial_capital=req.initial_capital
        )
        live_engine.start()
        log_event(
            "api",
            "forward_start",
            symbol=req.symbol,
            timeframe=req.timeframe,
            initial_capital=req.initial_capital,
        )
        return {
            "status": "SUCCESS",
            "message": f"Forward test active on {req.symbol} ({req.timeframe})",
        }
    except Exception as e:
        log_event("api", "forward_start_failed", level="error", symbol=req.symbol, error=str(e))
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/forward/stop")
async def api_stop_forward():
    global live_engine
    if live_engine is None or live_engine.status != "RUNNING":
        return {"status": "SUCCESS", "message": "Forward trader was already idle."}
    try:
        await live_engine.stop()
        log_event("api", "forward_stop")
        return {"status": "SUCCESS", "message": "Forward testing stopped."}
    except Exception as e:
        log_event("api", "forward_stop_failed", level="error", error=str(e))
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/forward/status")
def api_get_status():
    global live_engine
    if live_engine is None:
        return {
            "status": "IDLE",
            "symbol": "BTC/USDT",
            "timeframe": "1m",
            "metrics": {
                "initial_capital": 10000.0,
                "current_equity": 10000.0,
                "net_profit_usd": 0.0,
                "net_profit_pc": 0.0,
                "total_trades": 0,
                "win_rate_pc": 0.0,
                "cash": 10000.0,
                "current_price": 0.0,
            },
            "position": None,
            "trades": [],
            "logs": ["Click 'Start Forward Tester' to poll live ticks from CCXT public feeds."],
            "charts": {"equity": [], "price": []},
        }
    return live_engine.get_status()


def _reject_env_injection(name: str, value: str) -> str:
    """Reject control characters that would let a value inject extra lines into
    the .env file (CWE-93, newline/CRLF injection).

    Each setting is written as ``KEY=value\\n``; a newline embedded in a value —
    e.g. ``exchange="bybit\\nTESTNET=false"``, written last — appends a rogue
    ``TESTNET=false`` line that overrides the hardcoded ``TESTNET=true`` safety
    guard and silently flips the engine to live mainnet. Forbid any control
    character so a value can only ever be a single .env line."""
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value):
        raise HTTPException(status_code=400, detail=f"Invalid control character in {name}.")
    return value


# Venues whose id may be written to EXCHANGE_ID. The engine is Bybit-only; the
# allowlist (plus the control-char guard above) means EXCHANGE_ID can never be
# turned into an injection vector.
_ALLOWED_EXCHANGES = {"bybit"}


@app.post("/api/settings/save")
def api_save_settings(req: SettingsSaveRequest):
    try:
        # Validate every attacker-controllable field BEFORE it reaches the .env
        # writer: the endpoint is unauthenticated (localhost dashboard, reachable
        # via CSRF) and writes live-trading credentials + the testnet flag.
        api_key = _reject_env_injection("api_key", req.api_key)
        api_secret = _reject_env_injection("api_secret", req.api_secret)
        exchange = _reject_env_injection("exchange", req.exchange).strip().lower()
        if exchange not in _ALLOWED_EXCHANGES:
            raise HTTPException(status_code=400, detail=f"Unsupported exchange: {req.exchange!r}")

        # Save to environment variables
        os.environ["BYBIT_API_KEY"] = api_key
        os.environ["BYBIT_API_SECRET"] = api_secret

        # Write to .env file for persistence (repo-relative)
        env_path = os.path.join(PROJECT_ROOT, ".env")
        with open(env_path, "w") as f:
            f.write(f"BYBIT_API_KEY={api_key}\n")
            f.write(f"BYBIT_API_SECRET={api_secret}\n")
            f.write("TESTNET=true\n")
            f.write(f"EXCHANGE_ID={exchange}\n")

        # Hot-reload central settings
        importlib.reload(settings)

        # Audit the credential write — exchange + the enforced testnet flag only.
        # NEVER the api_key/api_secret: this trail is exposed via /api/logs and
        # must not leak secrets.
        log_event("api", "settings_saved", level="warning", exchange=exchange, testnet=True)
        return {
            "status": "SUCCESS",
            "message": f"Successfully updated broker to {exchange.upper()}. Credentials saved.",
        }
    except HTTPException:
        # A validation rejection (400) must reach the client as-is, not be
        # re-wrapped as a 500 by the catch-all below.
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── TSMOM strategy (the validated survivor) ────────────────────────────────────
# The EMA-cross strategy above has ~zero real edge (edge_gate FAILS). TSMOM at
# lb=720, daily rebalance, on BTC/ETH/SOL is the one signal that clears the
# project's significance bars. These endpoints expose its live decision and its
# programmatic deploy gate, reading the cached real OHLCV (deterministic).

TSMOM_MAJORS = ["BTC_USDT_USDT", "ETH_USDT_USDT", "SOL_USDT_USDT"]
TSMOM_CACHE = os.path.join(PROJECT_ROOT, "data", "cache")
TSMOM_LABEL = {
    "BTC_USDT_USDT": "BTC/USDT",
    "ETH_USDT_USDT": "ETH/USDT",
    "SOL_USDT_USDT": "SOL/USDT",
}


@app.get("/api/tsmom/signal")
def tsmom_signal(
    equity: float = 10000.0,
    lookback: int = settings.TSMOM_DEPLOY_PARAMS["lookback"],
    rebalance: int = settings.TSMOM_DEPLOY_PARAMS["rebalance"],
):
    """Today's TSMOM target positions for the deployable 3-major book (target
    only — does not place orders). Equal-capital split across the majors.
    Defaults to the live re-optimised config from settings.TSMOM_DEPLOY_PARAMS."""
    data = load_multiple_csv(TSMOM_CACHE, TSMOM_MAJORS, "1h")
    if not data:
        raise HTTPException(
            status_code=404,
            detail=(
                f"No cached OHLCV in {TSMOM_CACHE}. Run "
                "`python3 -m data.download_binance --symbols BTCUSDT ETHUSDT SOLUSDT "
                "--start 2021-01-01` first."
            ),
        )
    params = TsmomParams(
        **{**settings.TSMOM_DEPLOY_PARAMS, "lookback": lookback, "rebalance": rebalance}
    )
    targets = latest_target_positions(data, params)
    cap = equity / max(len(targets), 1)
    legs = []
    for sym, t in targets.items():
        pos = t["position"]
        legs.append(
            {
                "symbol": TSMOM_LABEL.get(sym, sym),
                "asof": str(t["asof"]),
                "direction": round(t["direction"], 3),
                "weight": round(t["weight"], 3),
                "target": round(pos, 3),
                "side": "LONG" if pos > 0 else "SHORT" if pos < 0 else "FLAT",
                "notional": round(cap * pos, 2),
            }
        )
    return {
        "config": {**settings.TSMOM_DEPLOY_PARAMS, "lookback": lookback, "rebalance": rebalance},
        "equity": equity,
        "capital_per_leg": round(cap, 2),
        "legs": legs,
    }


@app.get("/api/tsmom/backtest")
def tsmom_backtest(
    lookback: int = settings.TSMOM_DEPLOY_PARAMS["lookback"],
    rebalance: int = settings.TSMOM_DEPLOY_PARAMS["rebalance"],
    funding_bps: float = 1.0,
    initial_equity: float = 10000.0,
):
    """Historical performance of the equal-capital 3-major TSMOM book at the
    deployable config — headline metrics plus a downsampled equity curve for
    plotting. This is the track record behind the deploy-gate verdict."""
    from strategy.tsmom import backtest_tsmom_portfolio

    data = load_multiple_csv(TSMOM_CACHE, TSMOM_MAJORS, "1h")
    if not data:
        raise HTTPException(status_code=404, detail=f"No cached OHLCV in {TSMOM_CACHE}.")
    params = TsmomParams(
        **{**settings.TSMOM_DEPLOY_PARAMS, "lookback": lookback, "rebalance": rebalance}
    )
    m = backtest_tsmom_portfolio(
        data,
        params,
        fee_bps=settings.TAKER_FEE_BPS,
        slippage_bps=float(settings.SLIPPAGE_BPS),
        funding_bps=funding_bps,
        initial_equity=initial_equity,
    )
    if "error" in m:
        raise HTTPException(status_code=422, detail=m["error"])
    eq = m["equity_curve"]
    # Rebase the plotted curve so it starts at the initial capital, matching the
    # buy-and-hold benchmark line (which `da.buy_and_hold` anchors at its first
    # bar). Display-only: the validated metrics in ``m`` are left untouched.
    if len(eq) and float(eq.iloc[0]) != 0.0:
        eq = eq / float(eq.iloc[0]) * initial_equity
    step = max(1, len(eq) // 300)  # cap at ~300 points for the chart
    eq_ds = eq.iloc[::step]

    # Buy-and-hold BTC reference line + alpha/beta/IR vs the benchmark. The book
    # return per bar is the equal-capital mean of the per-asset net returns.
    book_ret = m["per_asset_returns"].mean(axis=1)
    btc_close = data["BTC_USDT_USDT"]["close"].astype(float)
    bh = da.buy_and_hold(btc_close, eq.index, initial_equity)
    bh_ds = bh.reindex(eq_ds.index)
    bstats = da.benchmark_stats(
        book_ret, btc_close.pct_change().reindex(book_ret.index), bars_per_year=24 * 365
    )
    return {
        "config": {"lookback": lookback, "rebalance": rebalance, "funding_bps": funding_bps},
        "metrics": {
            "sharpe": round(m["sharpe"], 3),
            "total_return": round(m["total_return"], 4),
            "cagr": round(m["cagr"], 4),
            "max_drawdown": round(m["max_drawdown"], 4),
            "calmar": round(m["calmar"], 3),
            "avg_pairwise_corr": round(m["avg_pairwise_corr"], 3),
            "n_assets": m["n_assets"],
        },
        "benchmark": {
            "label": "Buy & Hold BTC",
            "stats": bstats,
            "equity": [{"t": str(ts.date()), "v": round(float(v), 2)} for ts, v in bh_ds.items()],
        },
        "equity": [{"t": str(ts.date()), "v": round(float(v), 2)} for ts, v in eq_ds.items()],
    }


@app.get("/api/tsmom/gate")
def tsmom_deploy_gate(folds: int = 12, funding_bps: float = 1.0, n_boot: int = 1000):
    """Programmatic deploy go/no-go for the TSMOM book: PASS iff the 3-major book
    is return-level significant AND SOL clears the fold |t|>=2 bar, net of
    conservative funding. (n_boot kept modest so the request stays responsive.)"""
    data = load_multiple_csv(TSMOM_CACHE, TSMOM_MAJORS, "1h")
    if "SOL_USDT_USDT" not in data or len(data) < 2:
        raise HTTPException(status_code=404, detail="Need the 3 majors (incl. SOL) in data/cache.")
    r = tsmom_gate.deploy_gate(
        data, tsmom_gate.DEPLOY, funding_bps=funding_bps, folds=folds, n_boot=n_boot
    )
    b, s = r["book_return_level"], r["sol_fold"]
    return {
        "passed": r["passed"],
        "book_return_level": {
            "sharpe": b["sharpe_ann"],
            "hac_p": b["nw_p"],
            "ci_low": b["boot_ci_low"],
            "ci_high": b["boot_ci_high"],
            "passes": b["passes"],
        },
        "sol_fold": {"t": s.get("t"), "verdict": s.get("verdict"), "n_folds": s.get("n_folds")},
    }


@app.get("/api/alerts")
def get_alerts(limit: int = 100):
    """Return the most-recent alerts (newest first) from the alert history DB."""
    from live.alerter import get_alerter, HISTORY_LIMIT

    limit = max(1, min(int(limit), HISTORY_LIMIT))
    alerts = get_alerter().get_history(limit=limit)
    return {"count": len(alerts), "alerts": alerts}


@app.get("/api/logs")
def get_logs(
    limit: int = 100,
    component: Optional[str] = None,
    level: Optional[str] = None,
    event: Optional[str] = None,
):
    """Return recent structured decision-path events (newest first).

    These are the machine-readable JSON events emitted by the live engine via
    ``utils.obs_log.log_event`` — rebalance start/execute/veto/block, flatten,
    circuit-breaker trips, data outages — so an operator can audit *why* the
    daemon acted without grepping console output. Optional filters narrow by
    ``component`` (e.g. ``tsmom_daemon``), ``level`` (info/warning/error/...),
    or ``event`` key. ``limit`` is capped at 1000."""
    from utils.obs_log import read_events

    limit = max(1, min(int(limit), 1000))
    events = read_events(limit=limit, component=component, level=level, event=event)
    return {"count": len(events), "events": events}


@app.get("/api/metrics/live")
def api_metrics_live(days: int = 30):
    """Live performance time-series recorded by live/metrics.py: the equity curve
    over the last `days` days (default 30), cumulative realised funding paid, and
    the funding break-even status (green = at/under the ~0.7 bp/8h budget, red =
    over). Returns empty arrays cleanly when the live loop hasn't recorded yet."""
    from live.metrics import get_recorder

    days = max(1, min(int(days), 365))
    rec = get_recorder()
    curve = rec.equity_curve(days=days)
    status = rec.funding_status()
    return {
        "days": days,
        "count": len(curve),
        "equity_curve": [
            {
                "t": r["ts"],
                "epoch": r["epoch"],
                "equity": round(r["equity"], 2),
                "open_pnl": round(r["open_pnl"], 2),
                "realized_pnl": round(r["realized_pnl"], 2),
                "open_positions": r["open_positions"],
            }
            for r in curve
        ],
        "cumulative_funding": round(status["cumulative_funding"], 6),
        "breakeven_funding": round(status["breakeven_funding"], 6),
        "funding": {
            "cumulative": round(status["cumulative_funding"], 6),
            "breakeven": round(status["breakeven_funding"], 6),
            "ratio": round(status["ratio"], 4),
            "over_breakeven": status["over_breakeven"],
            "status": status["status"],
        },
    }


@app.get("/api/metrics/executions")
def api_metrics_executions(lookback: int = 200):
    """Maker-first execution quality over the most recent `lookback` legs:
    rolling maker-fill-rate, mean slippage-vs-arrival (bps), and taker-cross
    rate. The maker-fill-rate is the read on whether live execution clears the
    ~10.5% breakeven from EXECUTION_FINDINGS.md. Empty cleanly before any leg is
    recorded."""
    from live.metrics import get_recorder

    lookback = max(1, min(int(lookback), 5000))
    summary = get_recorder().execution_summary(lookback=lookback)
    mfr = summary["maker_fill_rate"]
    return {
        "lookback": lookback,
        "n_legs": summary["n_legs"],
        "maker_fill_rate": round(mfr, 4) if mfr is not None else None,
        "mean_slippage_vs_arrival_bps": (
            round(summary["mean_slippage_vs_arrival_bps"], 3)
            if summary["mean_slippage_vs_arrival_bps"] is not None
            else None
        ),
        "taker_cross_rate": (
            round(summary["taker_cross_rate"], 4)
            if summary["taker_cross_rate"] is not None
            else None
        ),
        "breakeven_maker_fill_rate": 0.105,
        "clears_breakeven": (mfr is not None and mfr >= 0.105),
    }


@app.get("/metrics")
def prometheus_metrics():
    """Prometheus-compatible exposition of the latest live snapshot (plain text,
    `metric value` per line). Point a Prometheus scrape job at this path."""
    from live.metrics import get_recorder

    rec = get_recorder()
    last = rec.latest() or {}
    status = rec.funding_status()
    execs = rec.execution_summary()
    metrics = {
        "trader_equity_usd": last.get("equity", 0.0),
        "trader_open_pnl_usd": last.get("open_pnl", 0.0),
        "trader_realized_pnl_usd": last.get("realized_pnl", 0.0),
        "trader_funding_paid_interval_usd": last.get("funding_paid", 0.0),
        "trader_cumulative_funding_usd": status["cumulative_funding"],
        "trader_breakeven_funding_usd": status["breakeven_funding"],
        "trader_funding_breakeven_ratio": status["ratio"],
        "trader_funding_over_breakeven": 1 if status["over_breakeven"] else 0,
        "trader_open_positions": last.get("open_positions", 0),
        "trader_last_snapshot_epoch": last.get("epoch", 0.0),
        "trader_exec_maker_fill_rate": execs["maker_fill_rate"] or 0.0,
        "trader_exec_mean_slippage_vs_arrival_bps": (execs["mean_slippage_vs_arrival_bps"] or 0.0),
        "trader_exec_taker_cross_rate": execs["taker_cross_rate"] or 0.0,
        "trader_exec_n_legs": execs["n_legs"],
    }
    helps = {
        "trader_equity_usd": "Account equity (wallet + unrealised PnL) in USDT",
        "trader_open_pnl_usd": "Unrealised PnL across open positions in USDT",
        "trader_realized_pnl_usd": "Booked PnL since baseline (closed trades, fees, funding)",
        "trader_funding_paid_interval_usd": "Realised funding paid in the latest interval",
        "trader_cumulative_funding_usd": "Cumulative realised funding paid since tracking began",
        "trader_breakeven_funding_usd": "Cumulative funding break-even budget (~0.7 bp/8h accrual)",
        "trader_funding_breakeven_ratio": "Cumulative funding divided by break-even budget",
        "trader_funding_over_breakeven": "1 if cumulative funding exceeds break-even, else 0",
        "trader_open_positions": "Number of open positions at the last snapshot",
        "trader_last_snapshot_epoch": "Unix time of the last recorded snapshot",
        "trader_exec_maker_fill_rate": "Rolling maker-fill-rate over recent legs (>=0.105 clears breakeven)",
        "trader_exec_mean_slippage_vs_arrival_bps": "Mean slippage vs arrival mid over recent legs (bps)",
        "trader_exec_taker_cross_rate": "Fraction of recent legs that crossed any taker remainder",
        "trader_exec_n_legs": "Number of execution legs in the rolling window",
    }
    lines = []
    for name, value in metrics.items():
        lines.append(f"# HELP {name} {helps[name]}")
        lines.append(f"# TYPE {name} gauge")
        lines.append(f"{name} {float(value)}")
    return Response(content="\n".join(lines) + "\n", media_type="text/plain; version=0.0.4")


@app.get("/api/tsmom/reopt/history")
def tsmom_reopt_history():
    """Parameter-stability history from run_monthly_reopt.py (reopt_history.csv).
    Returns one row per monthly run plus the live config, for the drift chart."""
    from analysis import reopt as _reopt

    hist_path = os.path.join(PROJECT_ROOT, "reopt_history.csv")
    rows = _reopt.load_history(hist_path)

    def _num(v):
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    history = [
        {
            "run_date": r.get("run_date", ""),
            "lookback": _num(r.get("lookback")),
            "target_vol": _num(r.get("target_vol")),
            "is_sharpe": _num(r.get("is_sharpe")),
            "oos_sharpe": _num(r.get("oos_sharpe")),
            "gate_passed": str(r.get("gate_passed", "")).lower() == "true",
            "flagged": str(r.get("flagged", "")).lower() == "true",
            "applied": str(r.get("applied", "")).lower() == "true",
            "note": r.get("note", ""),
        }
        for r in rows
    ]
    return {"live": settings.TSMOM_DEPLOY_PARAMS, "history": history}


# ── Dashboard reporting upgrades ───────────────────────────────────────────────
# Live signal strength, performance attribution, drawdown anatomy, a buy-and-hold
# benchmark, and a CSV trade export — all computed off the same cached real OHLCV
# and the same deployable TSMOM config the deploy gate validates.

# Deployable book config (lb=720, daily rebalance) — the one that clears the bars.
TSMOM_DEPLOY = {
    "lookback": 720,
    "vol_window": 336,
    "target_vol": 0.20,
    "max_leverage": 1.0,
    "rebalance": 24,
}


def _load_majors_or_404():
    """Load the 3-major cache or raise the standard reproducible-404."""
    data = load_multiple_csv(TSMOM_CACHE, TSMOM_MAJORS, "1h")
    if not data:
        raise HTTPException(
            status_code=404,
            detail=(
                f"No cached OHLCV in {TSMOM_CACHE}. Run "
                "`python3 -m data.download_binance --symbols BTCUSDT ETHUSDT SOLUSDT "
                "--start 2021-01-01` first."
            ),
        )
    return data


def _deploy_params(lookback: int, rebalance: int) -> TsmomParams:
    return TsmomParams(**{**TSMOM_DEPLOY, "lookback": lookback, "rebalance": rebalance})


@app.get("/signals", response_class=HTMLResponse)
def get_signals_page():
    """Standalone live-signal page (auto-refreshes every 5 min). The same data is
    also rendered inside the SPA dashboard's Live Signals tab."""
    page = os.path.join(static_path, "signals.html")
    if os.path.exists(page):
        return FileResponse(page)
    return HTMLResponse("<h1>Signals page missing</h1>", status_code=404)


@app.get("/api/signals")
def api_signals(lookback: int = 720, rebalance: int = 24):
    """Current TSMOM signal strength for each major: raw trailing momentum, the
    vol-targeted target exposure, and a 0-100 strength score. Reads the latest
    cached bar — this is the live decision a desk would act on today."""
    data = _load_majors_or_404()
    params = _deploy_params(lookback, rebalance)
    rows = da.signal_strengths(data, params)
    asof = max(str(r["asof"]) for r in rows) if rows else None
    signals = [
        {
            "symbol": TSMOM_LABEL.get(r["symbol"], r["symbol"]),
            "asof": str(r["asof"]),
            "momentum_pc": (
                round(r["momentum"] * 100, 3) if r["momentum"] == r["momentum"] else None
            ),
            "direction": round(r["direction"], 3),
            "vol_pc": round(r["vol"] * 100, 2) if r["vol"] == r["vol"] else None,
            "weight": round(r["weight"], 3),
            "target": round(r["position"], 3),
            "side": r["side"],
            "strength": r["strength"],
        }
        for r in rows
    ]
    return {
        "config": {**TSMOM_DEPLOY, "lookback": lookback, "rebalance": rebalance},
        "asof": asof,
        "signals": signals,
    }


@app.get("/api/tsmom/attribution")
def api_attribution(lookback: int = 720, rebalance: int = 24, funding_bps: float = 1.0):
    """Decompose the book's return by signal direction, asset, year and market
    regime (trending vs choppy). Each breakdown is additive and sums to the same
    total, so the shares are directly comparable."""
    data = _load_majors_or_404()
    params = _deploy_params(lookback, rebalance)
    res = da.attribution(
        data,
        params,
        fee_bps=settings.TAKER_FEE_BPS,
        slippage_bps=float(settings.SLIPPAGE_BPS),
        funding_bps=funding_bps,
    )
    if "error" in res:
        raise HTTPException(status_code=422, detail=res["error"])
    # Relabel asset buckets to friendly symbols.
    for row in res["by_asset"]:
        row["bucket"] = TSMOM_LABEL.get(row["bucket"], row["bucket"])
    return res


@app.get("/api/tsmom/drawdowns")
def api_drawdowns(
    lookback: int = 720,
    rebalance: int = 24,
    funding_bps: float = 1.0,
    top: int = 10,
    min_depth: float = 0.01,
):
    """Every distinct drawdown episode of the book equity curve: peak (start),
    trough and recovery dates, depth, and durations — deepest first."""
    data = _load_majors_or_404()
    params = _deploy_params(lookback, rebalance)
    panel = da.book_panel(
        data,
        params,
        fee_bps=settings.TAKER_FEE_BPS,
        slippage_bps=float(settings.SLIPPAGE_BPS),
        funding_bps=funding_bps,
    )
    if "error" in panel:
        raise HTTPException(status_code=422, detail=panel["error"])
    periods = da.drawdown_periods(panel["equity"], top=top, min_depth=min_depth)
    return {"count": len(periods), "drawdowns": periods}


@app.get("/api/tsmom/benchmark")
def api_benchmark(
    lookback: int = 720,
    rebalance: int = 24,
    funding_bps: float = 1.0,
    initial_equity: float = 10000.0,
):
    """The book vs a buy-and-hold BTC benchmark: both equity curves (downsampled
    for plotting) and the alpha / beta / information-ratio stats of the book
    against the benchmark."""
    data = _load_majors_or_404()
    params = _deploy_params(lookback, rebalance)
    panel = da.book_panel(
        data,
        params,
        fee_bps=settings.TAKER_FEE_BPS,
        slippage_bps=float(settings.SLIPPAGE_BPS),
        funding_bps=funding_bps,
    )
    if "error" in panel:
        raise HTTPException(status_code=422, detail=panel["error"])
    idx = panel["equity"].index
    # Rebase the book curve to start at the initial capital so it shares a
    # starting point with the buy-and-hold line (which `da.buy_and_hold`
    # anchors at its first bar). Display-only; the alpha/beta stats below are
    # computed from per-bar returns, not this rebased level.
    book_eq = panel["equity"]
    base = float(book_eq.iloc[0]) if len(book_eq) else 1.0
    strat_eq = (book_eq / base if base else book_eq) * initial_equity
    btc_close = data["BTC_USDT_USDT"]["close"].astype(float)
    bh = da.buy_and_hold(btc_close, idx, initial_equity)
    stats = da.benchmark_stats(
        panel["book_ret"], btc_close.pct_change().reindex(idx), bars_per_year=24 * 365
    )
    step = max(1, len(idx) // 300)
    s_ds, b_ds = strat_eq.iloc[::step], bh.iloc[::step]
    return {
        "config": {"lookback": lookback, "rebalance": rebalance, "funding_bps": funding_bps},
        "benchmark_label": "Buy & Hold BTC",
        "stats": stats,
        "strategy_equity": [
            {"t": str(ts.date()), "v": round(float(v), 2)} for ts, v in s_ds.items()
        ],
        "benchmark_equity": [
            {"t": str(ts.date()), "v": round(float(v), 2)} for ts, v in b_ds.items()
        ],
    }


@app.get("/api/trades/export")
def api_export_trades(source: str = "tsmom", lookback: int = 720, rebalance: int = 24):
    """Export trade records as a downloadable CSV.

    source=tsmom (default): the reconstructed round-trip ledger of the deployable
        TSMOM book (reproducible from the cache).
    source=live: the live forward-tester's executed trades (empty header-only CSV
        when the engine is idle / has no fills yet).
    """
    if source == "live":
        fields = [
            "type",
            "entry_time",
            "exit_time",
            "entry_price",
            "exit_price",
            "size",
            "net_pnl",
            "pnl_pc",
            "exit_reason",
        ]
        trades = live_engine.trades if live_engine is not None else []
        filename = "live_trades.csv"
    elif source == "tsmom":
        data = _load_majors_or_404()
        params = _deploy_params(lookback, rebalance)
        trades = da.trade_ledger(data, params)
        # Friendly symbols in the export.
        for t in trades:
            t["symbol"] = TSMOM_LABEL.get(t["symbol"], t["symbol"])
        fields = [
            "symbol",
            "side",
            "entry_time",
            "exit_time",
            "entry_price",
            "exit_price",
            "bars_held",
            "avg_target",
            "return_pct",
        ]
        filename = "tsmom_trades.csv"
    else:
        raise HTTPException(status_code=400, detail="source must be 'tsmom' or 'live'.")

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    for t in trades:
        writer.writerow(t)
    return Response(
        content=buf.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host=DASHBOARD_HOST, port=DASHBOARD_PORT, reload=True)
