import os
import asyncio
import importlib
import re
import secrets
from fastapi import FastAPI, Depends, Header, HTTPException, Query
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse
from pydantic import BaseModel, Field
from typing import Optional, List, Literal
import pandas as pd
import threading

# Load central configuration & dependencies from the cloned Bybit engine
from config.settings import StrategyParams, RiskParams, EXCHANGE_ID
import config.settings as settings
from data.fetcher import fetch_ohlcv
from backtest.engine import run_backtest
from backtest.optimizer import grid_search
from live.trader import LiveTrader
# TSMOM — the validated survivor (see results/TSMOM_*_FINDINGS.md)
from strategy.tsmom import TsmomParams, latest_target_positions
from data.csv_loader import load_multiple_csv
import analysis.tsmom_gate as tsmom_gate

app = FastAPI(title="Antigravity Unified Algorithmic Trading Engine")
env_file_lock = threading.Lock()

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


def require_admin(x_admin_token: Optional[str] = Header(default=None)) -> None:
    """Disable sensitive dashboard controls unless an explicit token is configured."""
    expected = os.getenv("DASHBOARD_ADMIN_TOKEN", "")
    if not expected:
        raise HTTPException(status_code=503, detail="Dashboard admin controls are disabled")
    if not x_admin_token or not secrets.compare_digest(x_admin_token, expected):
        raise HTTPException(status_code=403, detail="Invalid dashboard admin token")


def _update_env_file(path: str, updates: dict[str, str]) -> None:
    """Update selected .env keys while preserving unrelated configuration."""
    for key in updates:
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            raise ValueError(f"Invalid environment key: {key!r}")
    for value in updates.values():
        if "\n" in value or "\r" in value:
            raise ValueError("Environment values must not contain newlines")
    def format_value(value: str) -> str:
        if value.strip() != value or any(char in value for char in "#'\"\\=$"):
            return "'" + value.replace("\\", "\\\\").replace("'", "\\'") + "'"
        return value
    tmp = f"{path}.tmp"
    with env_file_lock:
        lines = []
        seen = set()
        if os.path.exists(path):
            with open(path, encoding="utf-8") as existing:
                lines = existing.read().splitlines()
        out = []
        for line in lines:
            key = line.split("=", 1)[0].strip() if "=" in line and not line.lstrip().startswith("#") else None
            if key in updates:
                out.append(f"{key}={format_value(updates[key])}")
                seen.add(key)
            else:
                out.append(line)
        for key, value in updates.items():
            if key not in seen:
                out.append(f"{key}={format_value(value)}")
        try:
            with open(tmp, "w", encoding="utf-8") as target:
                target.write("\n".join(out) + "\n")
                target.flush()
                os.fsync(target.fileno())
            os.replace(tmp, path)
            dir_fd = os.open(os.path.dirname(path) or ".", os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except Exception:
            try:
                os.unlink(tmp)
            except FileNotFoundError:
                pass
            raise

# ── API Models ────────────────────────────────────────────────────────────────

class BacktestRequest(BaseModel):
    symbol: Literal["BTC/USDT", "ETH/USDT", "SOL/USDT", "DOGE/USDT"] = "BTC/USDT"
    timeframe: Literal["15m", "1h", "4h", "1d"] = "1h"
    start_date: str = "2025-01-01"
    end_date: str = "2026-05-01"
    initial_capital: float = Field(10000.0, gt=0, le=1_000_000_000)
    ema_fast: int = Field(20, ge=2, le=500)
    ema_slow: int = Field(50, ge=3, le=1000)
    atr_multiplier: float = Field(2.0, gt=0, le=20)
    rsi_oversold: int = Field(35, ge=0, le=100)
    rsi_overbought: int = Field(65, ge=0, le=100)
    risk_pc: float = Field(0.01, gt=0, le=0.10)
    enable_shorting: bool = True

class OptimizationRequest(BaseModel):
    symbol: Literal["BTC/USDT", "ETH/USDT", "SOL/USDT", "DOGE/USDT"] = "BTC/USDT"
    timeframe: Literal["15m", "1h", "4h", "1d"] = "1h"
    start_date: str = "2025-01-01"
    end_date: str = "2026-05-01"
    initial_capital: float = Field(10000.0, gt=0, le=1_000_000_000)
    ema_fast_range: List[int] = Field(default_factory=lambda: [15, 20], min_items=1, max_items=3)
    ema_slow_range: List[int] = Field(default_factory=lambda: [40, 50], min_items=1, max_items=3)
    atr_mult_range: List[float] = Field(default_factory=lambda: [1.5, 2.0], min_items=1, max_items=3)
    rsi_low_range: List[int] = Field(default_factory=lambda: [30, 40], min_items=1, max_items=3)
    rsi_high_range: List[int] = Field(default_factory=lambda: [60, 70], min_items=1, max_items=3)
    enable_shorting: bool = True

class ForwardStartRequest(BaseModel):
    symbol: Literal["BTC/USDT", "ETH/USDT", "SOL/USDT", "DOGE/USDT"] = "BTC/USDT"
    timeframe: Literal["1m", "5m", "15m", "1h", "4h", "1d"] = "1m"
    initial_capital: float = Field(10000.0, gt=0, le=1_000_000_000)

class SettingsSaveRequest(BaseModel):
    exchange: Literal["bybit"] = "bybit"
    environment: Literal["paper", "testnet"] = "paper"
    api_key: str = Field("", max_length=512)
    api_secret: str = Field("", max_length=512)
    risk_ratio: float = Field(0.01, gt=0, le=0.10)
    default_fee: float = Field(0.0015, ge=0, le=0.10)
    slippage: float = Field(0.0005, ge=0, le=0.10)


def _slice_requested_dates(df: pd.DataFrame, start_date: str, end_date: str) -> pd.DataFrame:
    try:
        start_ts = pd.to_datetime(start_date, utc=True)
        end_ts = pd.to_datetime(end_date, utc=True)
    except (TypeError, ValueError) as e:
        raise HTTPException(status_code=422, detail=f"Invalid date range: {e}") from e
    if start_ts >= end_ts:
        raise HTTPException(status_code=422, detail="start_date must be before end_date")
    return df.loc[start_ts:end_ts]


def _validate_backtest_params(req: BacktestRequest) -> None:
    if req.ema_fast >= req.ema_slow:
        raise HTTPException(status_code=422, detail="ema_fast must be less than ema_slow")
    if req.rsi_oversold >= req.rsi_overbought:
        raise HTTPException(status_code=422, detail="rsi_oversold must be less than rsi_overbought")


def _optimizer_grid(req: OptimizationRequest) -> dict[str, list]:
    ranges = {
        "ema_fast": req.ema_fast_range,
        "ema_slow": req.ema_slow_range,
        "atr_sl_mult": req.atr_mult_range,
        "atr_tp_mult": [value * 1.5 for value in req.atr_mult_range],
        "rsi_os": req.rsi_low_range,
        "rsi_ob": req.rsi_high_range,
    }
    limits = {
        "ema_fast": (2, 500), "ema_slow": (3, 1000),
        "atr_sl_mult": (0, 20), "rsi_os": (0, 100), "rsi_ob": (0, 100),
    }
    for name, (low, high) in limits.items():
        if any(value <= low if name == "atr_sl_mult" else value < low
               for value in ranges[name]) or any(value > high for value in ranges[name]):
            raise HTTPException(status_code=422, detail=f"{name} range contains an invalid value")
    return ranges


# ── Live Web Trader Engine (Paper/Testnet Dual Mode) ──────────────────────────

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
            if self._thread.is_alive():
                self.status = "STOPPING"
                return False
            self._thread = None
        self.status = "IDLE"
        return True

    def get_status(self):
        equity = self.trader.risk.equity
        positions = self.trader.risk.open_positions
        pos = positions.get(self.symbol)
        position = None if pos is None else {
            "type": pos.side, "entry_price": pos.entry, "size": pos.size,
            "stop_loss": pos.sl, "take_profit": pos.tp,
            "entry_time": str(pos.entry_time),
            "unrealized_pnl_usd": None, "unrealized_pnl_pc": None,
        }
        return {
            "symbol": self.symbol, "timeframe": self.timeframe, "status": self.status,
            "metrics": {
                "initial_capital": self.initial_capital, "current_equity": equity,
                "net_profit_usd": equity - self.initial_capital,
                "net_profit_pc": (equity / self.initial_capital - 1) * 100,
                "total_trades": 0, "win_rate_pc": 0.0, "cash": equity,
                "current_price": 0.0,
            },
            "position": position, "pending_entries": self.trader.pending_entries,
            "trades": [], "logs": [], "charts": {"equity": [], "price": []},
        }


# Global live instance for the dashboard adapter around the shared live service.
live_engine: Optional[SharedLiveWebTrader] = None
live_engine_lock = threading.Lock()

# ── API Endpoint Routing ──────────────────────────────────────────────────────

@app.get("/")
def get_index():
    index_file = os.path.join(static_path, "index.html")
    if os.path.exists(index_file):
        return FileResponse(index_file)
    return HTMLResponse("<h1>Antigravity Automated Trader API</h1>")

@app.get("/api/symbols")
def get_symbols():
    return {
        "symbols": [
            "BTC/USDT", "ETH/USDT", "SOL/USDT", "DOGE/USDT"
        ],
        "timeframes": ["15m", "1h", "4h", "1d"]
    }

@app.post("/api/backtest")
def run_api_backtest(req: BacktestRequest, _: None = Depends(require_admin)):
    try:
        symbol = format_symbol(req.symbol)
        _validate_backtest_params(req)

        # Load historical candles
        df = fetch_ohlcv(symbol, req.timeframe, since_days=365)

        # Split by custom date bounds if requested
        df = _slice_requested_dates(df, req.start_date, req.end_date)

        if df.empty or len(df) < 50:
            raise HTTPException(status_code=400, detail=f"Insufficient candle count for symbol {symbol} in the requested date range.")

        # Instantiate strategy parameters
        params = StrategyParams(
            ema_fast=req.ema_fast,
            ema_slow=req.ema_slow,
            atr_sl_mult=req.atr_multiplier,
            atr_tp_mult=req.atr_multiplier * 1.5, # Maintain 1.5 reward-risk ratio
            rsi_os=req.rsi_oversold,
            rsi_ob=req.rsi_overbought
        )

        # Configure Risk limits
        risk_params = RiskParams(
            risk_per_trade=req.risk_pc,
            min_rrr=1.5
        )

        # Execute historical backtester from copied modules
        result = run_backtest(
            df_raw=df,
            symbol=symbol,
            params=params,
            risk_params=risk_params,
            initial_equity=req.initial_capital
        )

        # Map trades
        trades_list = []
        for t in result.trades:
            trades_list.append({
                "type": t.side,
                "entry_time": t.entry_time.strftime("%Y-%m-%d %H:%M:%S") if hasattr(t.entry_time, "strftime") else str(t.entry_time),
                "exit_time": t.exit_time.strftime("%Y-%m-%d %H:%M:%S") if hasattr(t.exit_time, "strftime") else str(t.exit_time),
                "entry_price": float(t.entry_price),
                "exit_price": float(t.exit_price),
                "fee": float(t.entry_price * t.size * 0.00055 * 2),
                "net_pnl": float(t.pnl),
                "pnl_pc": float(t.pnl_pct * 100),
                "exit_reason": t.exit_reason
            })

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

        return {
            'metrics': {
                'initial_capital': float(req.initial_capital),
                'final_equity': float(m['final_equity']),
                'net_profit_usd': float(m['final_equity']) - req.initial_capital,
                'net_profit_pc': float(m['total_return'].replace("%","")),
                'max_drawdown_pc': float(m['max_drawdown'].replace("%","").replace("-","")),
                'max_drawdown_usd': (float(m['max_drawdown'].replace("%","").replace("-","")) / 100.0) * req.initial_capital,
                'sharpe_ratio': float(m['sharpe']),
                'sortino_ratio': float(m['sortino']),
                'recovery_factor': float(m['calmar']), # Calmar ratio represents recovery factor
                'total_trades': int(m['n_trades']),
                'win_rate_pc': float(m['win_rate'].replace("%","")),
                'profit_factor': float(m['profit_factor']) if m['profit_factor'] != '∞' else 99.0,
                'avg_trade_pnl_usd': 0.0,
                'avg_trade_duration_seconds': 0,
                'total_fees_usd': 0.0
            },
            'trades': trades_list,
            'charts': {
                'equity': equity_chart,
                'drawdown': drawdown_chart,
                'price': price_chart
            }
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/optimize")
def run_api_optimize(req: OptimizationRequest, _: None = Depends(require_admin)):
    try:
        symbol = format_symbol(req.symbol)
        param_grid = _optimizer_grid(req)

        # Load candles
        df = fetch_ohlcv(symbol, req.timeframe, since_days=365)
        df = _slice_requested_dates(df, req.start_date, req.end_date)

        if df.empty or len(df) < 100:
            raise HTTPException(status_code=400, detail="Insufficient candles for optimizer split. Require > 100 bars.")

        # Split: 70% In-sample train, 30% Out-of-sample validation
        split_idx = int(len(df) * 0.7)
        train_df = df.iloc[:split_idx]
        test_df = df.iloc[split_idx:]

        # Grid Search on In-Sample
        best_params, best_score, results_df = grid_search(train_df, symbol, param_grid=param_grid)

        if best_params is None:
            raise HTTPException(status_code=500, detail="Optimizer failed to find a profitable parameters combo.")

        # Test optimal parameters on unseen Out-of-Sample test set
        oos_result = run_backtest(
            df_raw=test_df,
            symbol=symbol,
            params=best_params,
            initial_equity=req.initial_capital
        )
        oos_metrics = oos_result.metrics()

        # Parse permutation rankings
        rankings = []
        for _, row in results_df.head(20).iterrows():
            rankings.append({
                "parameters": {
                    "ema_fast_period": int(row["ema_fast"]),
                    "ema_slow_period": int(row["ema_slow"]),
                    "atr_multiplier": float(row["atr_sl_mult"]),
                    "rsi_oversold": int(row["rsi_os"]),
                    "rsi_overbought": int(row["rsi_ob"])
                },
                "metrics": {
                    "net_profit_pc": float(row["score"] * 12.0), # synthetic proxy
                    "sharpe_ratio": float(row["score"]),
                    "max_drawdown_pc": 0.0,
                    "total_trades": int(row["n_trades"])
                }
            })

        equity_chart = []
        for t, v in oos_result.equity_curve.items():
            ts = int(t.timestamp()) if hasattr(t, "timestamp") else 0
            equity_chart.append({"time": ts, "value": float(v)})

        return {
            'best_parameters': {
                'ema_fast_period': int(best_params.ema_fast),
                'ema_slow_period': int(best_params.ema_slow),
                'atr_multiplier': float(best_params.atr_sl_mult),
                'rsi_oversold': int(best_params.rsi_os),
                'rsi_overbought': int(best_params.rsi_ob)
            },
            'in_sample_results': rankings,
            'out_of_sample_metrics': {
                'initial_capital': float(req.initial_capital),
                'final_equity': float(oos_metrics['final_equity']),
                'net_profit_usd': float(oos_metrics['final_equity']) - req.initial_capital,
                'net_profit_pc': float(oos_metrics['total_return'].replace("%","")),
                'max_drawdown_pc': float(oos_metrics['max_drawdown'].replace("%","").replace("-","")),
                'max_drawdown_usd': 0.0,
                'sharpe_ratio': float(oos_metrics['sharpe']),
                'sortino_ratio': float(oos_metrics['sortino']),
                'win_rate_pc': float(oos_metrics['win_rate'].replace("%","")),
                'profit_factor': float(oos_metrics['profit_factor']) if oos_metrics['profit_factor'] != '∞' else 99.0,
            },
            'out_of_sample_trades': [],
            'out_of_sample_charts': {
                'equity': equity_chart
            }
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/forward/start")
def api_start_forward(req: ForwardStartRequest, _: None = Depends(require_admin)):
    global live_engine
    try:
        with live_engine_lock:
            if live_engine is not None and live_engine.status != "IDLE":
                raise HTTPException(status_code=400, detail=(
                    "Forward trader is already active or stopping."))
            live_engine = SharedLiveWebTrader(
                symbol=req.symbol,
                timeframe=req.timeframe,
                initial_capital=req.initial_capital
            )
            live_engine.start()
        return {"status": "SUCCESS", "message": f"Forward test active on {req.symbol} ({req.timeframe})"}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/forward/stop")
async def api_stop_forward(_: None = Depends(require_admin)):
    global live_engine
    with live_engine_lock:
        engine = live_engine
        if engine is None or engine.status == "IDLE":
            return {"status": "SUCCESS", "message": "Forward trader was already idle."}
        if engine.status == "STOPPING":
            raise HTTPException(status_code=409, detail=(
                "Forward trader is still stopping. Wait for the worker loop to exit."))
        engine.status = "STOPPING"
    try:
        if not await engine.stop():
            raise HTTPException(status_code=409, detail=(
                "Forward trader is still stopping. Wait for the worker loop to exit."))
        return {"status": "SUCCESS", "message": "Forward testing stopped."}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/forward/status")
def api_get_status(_: None = Depends(require_admin)):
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
                "current_price": 0.0
            },
            "position": None,
            "trades": [],
            "logs": ["Click 'Start Forward Tester' to poll live ticks from CCXT public feeds."],
            "charts": {
                "equity": [],
                "price": []
            }
        }
    return live_engine.get_status()

@app.post("/api/settings/save")
def api_save_settings(req: SettingsSaveRequest, _: None = Depends(require_admin)):
    try:
        if req.exchange != "bybit":
            raise HTTPException(status_code=400, detail="Dashboard supports Bybit only")
        if req.environment not in {"paper", "testnet"}:
            raise HTTPException(status_code=400, detail="Dashboard supports paper or testnet only")
        # Write to .env file for persistence (repo-relative)
        env_path = os.path.join(PROJECT_ROOT, ".env")
        _update_env_file(env_path, {
            "BYBIT_API_KEY": req.api_key,
            "BYBIT_API_SECRET": req.api_secret,
            "TESTNET": "true",
        })

        # Update this process only after durable validation succeeds.
        os.environ["BYBIT_API_KEY"] = req.api_key
        os.environ["BYBIT_API_SECRET"] = req.api_secret

        # Hot-reload central settings
        importlib.reload(settings)

        return {"status": "SUCCESS", "message": f"Successfully updated broker to {req.exchange.upper()}. Credentials saved."}
    except HTTPException:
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
TSMOM_LABEL = {"BTC_USDT_USDT": "BTC/USDT", "ETH_USDT_USDT": "ETH/USDT",
               "SOL_USDT_USDT": "SOL/USDT"}


@app.get("/api/tsmom/signal")
def tsmom_signal(
    equity: float = Query(10000.0, gt=0, le=1_000_000_000),
    lookback: int = Query(720, ge=24, le=24 * 365 * 5),
    rebalance: int = Query(24, ge=1, le=24 * 30),
):
    """Today's TSMOM target positions for the deployable 3-major book (target
    only — does not place orders). Equal-capital split across the majors."""
    data = load_multiple_csv(TSMOM_CACHE, TSMOM_MAJORS, "1h")
    if not data:
        raise HTTPException(status_code=404, detail=(
            f"No cached OHLCV in {TSMOM_CACHE}. Run "
            "`python3 -m data.download_binance --symbols BTCUSDT ETHUSDT SOLUSDT "
            "--start 2021-01-01` first."))
    params = TsmomParams(lookback=lookback, vol_window=336, target_vol=0.20,
                         max_leverage=1.0, rebalance=rebalance)
    targets = latest_target_positions(data, params)
    cap = equity / max(len(targets), 1)
    legs = []
    for sym, t in targets.items():
        pos = t["position"]
        legs.append({
            "symbol": TSMOM_LABEL.get(sym, sym),
            "asof": str(t["asof"]),
            "direction": round(t["direction"], 3),
            "weight": round(t["weight"], 3),
            "target": round(pos, 3),
            "side": "LONG" if pos > 0 else "SHORT" if pos < 0 else "FLAT",
            "notional": round(cap * pos, 2),
        })
    return {
        "config": {"lookback": lookback, "vol_window": 336, "target_vol": 0.20,
                   "max_leverage": 1.0, "rebalance": rebalance},
        "equity": equity, "capital_per_leg": round(cap, 2), "legs": legs,
    }


@app.get("/api/tsmom/backtest")
def tsmom_backtest(
    lookback: int = Query(720, ge=24, le=24 * 365 * 5),
    rebalance: int = Query(24, ge=1, le=24 * 30),
    funding_bps: float = Query(1.0, ge=0, le=100),
    initial_equity: float = Query(10000.0, gt=0, le=1_000_000_000),
    _: None = Depends(require_admin),
):
    """Historical performance of the equal-capital 3-major TSMOM book at the
    deployable config — headline metrics plus a downsampled equity curve for
    plotting. This is the track record behind the deploy-gate verdict."""
    from strategy.tsmom import backtest_tsmom_portfolio
    data = load_multiple_csv(TSMOM_CACHE, TSMOM_MAJORS, "1h")
    if not data:
        raise HTTPException(status_code=404,
                            detail=f"No cached OHLCV in {TSMOM_CACHE}.")
    params = TsmomParams(lookback=lookback, vol_window=336, target_vol=0.20,
                         max_leverage=1.0, rebalance=rebalance)
    m = backtest_tsmom_portfolio(data, params, fee_bps=settings.TAKER_FEE_BPS,
                                 slippage_bps=float(settings.SLIPPAGE_BPS),
                                 funding_bps=funding_bps,
                                 initial_equity=initial_equity)
    if "error" in m:
        raise HTTPException(status_code=422, detail=m["error"])
    eq = m["equity_curve"]
    step = max(1, len(eq) // 300)  # cap at ~300 points for the chart
    eq_ds = eq.iloc[::step]
    return {
        "config": {"lookback": lookback, "rebalance": rebalance,
                   "funding_bps": funding_bps},
        "metrics": {
            "sharpe": round(m["sharpe"], 3),
            "total_return": round(m["total_return"], 4),
            "cagr": round(m["cagr"], 4),
            "max_drawdown": round(m["max_drawdown"], 4),
            "calmar": round(m["calmar"], 3),
            "avg_pairwise_corr": round(m["avg_pairwise_corr"], 3),
            "n_assets": m["n_assets"],
        },
        "equity": [{"t": str(ts.date()), "v": round(float(v), 2)}
                   for ts, v in eq_ds.items()],
    }


@app.get("/api/tsmom/gate")
def tsmom_deploy_gate(
    folds: int = Query(12, ge=2, le=52),
    funding_bps: float = Query(1.0, ge=0, le=100),
    n_boot: int = Query(1000, ge=100, le=10_000),
    _: None = Depends(require_admin),
):
    """Programmatic deploy go/no-go for the TSMOM book: PASS iff the 3-major book
    is return-level significant AND SOL clears the fold |t|>=2 bar, net of
    conservative funding. (n_boot kept modest so the request stays responsive.)"""
    data = load_multiple_csv(TSMOM_CACHE, TSMOM_MAJORS, "1h")
    if "SOL_USDT_USDT" not in data or len(data) < 2:
        raise HTTPException(status_code=404,
                            detail="Need the 3 majors (incl. SOL) in data/cache.")
    r = tsmom_gate.deploy_gate(data, tsmom_gate.DEPLOY, funding_bps=funding_bps,
                               folds=folds, n_boot=n_boot)
    b, s = r["book_return_level"], r["sol_fold"]
    return {
        "passed": r["passed"],
        "book_return_level": {
            "sharpe": b["sharpe_ann"], "hac_p": b["nw_p"],
            "ci_low": b["boot_ci_low"], "ci_high": b["boot_ci_high"],
            "passes": b["passes"],
        },
        "sol_fold": {"t": s.get("t"), "verdict": s.get("verdict"),
                     "n_folds": s.get("n_folds")},
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8080, reload=True)
