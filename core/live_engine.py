import asyncio
from datetime import datetime, timezone
import pandas as pd
import numpy as np
from core.data_manager import DataManager
from core.strategy import VATFMRStrategy


def _positive_float(value, label):
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a positive finite number")
    try:
        normalized = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a positive finite number") from exc
    if not np.isfinite(normalized) or normalized <= 0:
        raise ValueError(f"{label} must be a positive finite number")
    return normalized


class LiveTradingEngine:
    """
    Asynchronous Forward-Testing / Paper Trading Engine.
    Polls live market data from CCXT public endpoints, tracks ticker changes,
    calculates real-time PnL, executes mock orders, and records live trade logs.
    """
    def __init__(self, symbol="BTC/USDT", timeframe="1m", initial_capital=10000.0):
        initial_capital = _positive_float(initial_capital, "initial_capital")
        self.symbol = symbol
        self.timeframe = timeframe
        self.initial_capital = initial_capital

        self.data_manager = DataManager()
        self.strategy = VATFMRStrategy(enable_shorting=True) # Let's enable shorting in live/paper trading for demo

        self.cash = initial_capital
        self.position = None # same structure as backtester
        self.trades = []
        self.status = "IDLE" # IDLE, RUNNING, STOPPED
        self.logs = []
        self.equity_history = []

        self.last_candle_timestamp = None
        self._run_task = None

    def log(self, message):
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        formatted = f"[{timestamp}] {message}"
        print(formatted)
        self.logs.append(formatted)
        if len(self.logs) > 500:
            self.logs.pop(0)

    def get_equity(self, current_price):
        if self.position is None:
            return self.cash
        p = self.position
        if p['type'] == 'long':
            return self.cash + (p['size'] * current_price)
        else: # short
            pnl = (p['entry_price'] - current_price) * p['size']
            return p['pre_trade_cash'] + pnl - p['entry_fee']

    def start(self):
        if self.status != "IDLE":
            return
        self.status = "RUNNING"
        self.log(f"Starting Live Forward Testing on {self.symbol} ({self.timeframe}) with ${self.initial_capital:,.2f} paper balance.")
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
        self.log("Forward Trading Engine stopped.")

    async def _main_loop(self):
        try:
            # 1. Initial download of historical data to warm up indicators
            self.log("Warming up indicators with historical data...")
            # Get last 200 candles to compute indicators
            while self.status == "RUNNING":
                df = self.data_manager.fetch_live_ohlcv(self.symbol, self.timeframe, limit=300)
                if df is not None and len(df) >= 200:
                    break
                self.log("Failed to fetch warmup data. Retrying in 10 seconds...")
                await asyncio.sleep(10)
            if self.status != "RUNNING":
                return

            self.log(f"Successfully loaded {len(df)} warmup candles. Calculating technical indicators...")
            df = self.strategy.calculate_indicators(df)
            self.last_candle_timestamp = df.index[-1]
            self.log(f"Indicators warmed up. Last historical candle: {self.last_candle_timestamp}")

            # Record initial equity
            current_price = _positive_float(df['close'].iloc[-1], "warmup close")
            self.equity_history.append({
                'timestamp': datetime.now(timezone.utc),
                'equity': self.get_equity(current_price),
                'price': current_price
            })

            # 2. Start checking live ticks
            while self.status == "RUNNING":
                # Get current ticker price
                ticker = self.data_manager.fetch_ticker(self.symbol)
                if not isinstance(ticker, dict):
                    await asyncio.sleep(2)
                    continue

                try:
                    price = _positive_float(ticker.get('last'), "ticker price")
                except ValueError as exc:
                    self.log(f"Ignoring invalid ticker for {self.symbol}: {exc}")
                    await asyncio.sleep(2)
                    continue
                now_dt = ticker['timestamp']

                # A. Evaluate active position exits in real-time (tick-level stop loss / take profit)
                if self.position is not None:
                    p = self.position
                    closed = False
                    exit_reason = ""
                    exit_price = price

                    if p['type'] == 'long':
                        if price > p['highest_price']:
                            p['highest_price'] = price
                            # Fetch current live candles to update ATR dynamically if needed
                            # For simplicity we use the last candle's ATR
                            last_atr = df['atr'].iloc[-1] if 'atr' in df.columns else price * 0.015
                            new_sl = price - (self.strategy.atr_multiplier * last_atr)
                            if new_sl > p['stop_loss']:
                                p['stop_loss'] = new_sl

                        if price <= p['stop_loss']:
                            closed = True
                            exit_price = p['stop_loss']
                            exit_reason = "Stop Loss (Tick)"
                        elif price >= p['take_profit']:
                            closed = True
                            exit_price = p['take_profit']
                            exit_reason = "Take Profit (Tick)"

                    elif p['type'] == 'short':
                        if price < p['lowest_price']:
                            p['lowest_price'] = price
                            last_atr = df['atr'].iloc[-1] if 'atr' in df.columns else price * 0.015
                            new_sl = price + (self.strategy.atr_multiplier * last_atr)
                            if new_sl < p['stop_loss']:
                                p['stop_loss'] = new_sl

                        if price >= p['stop_loss']:
                            closed = True
                            exit_price = p['stop_loss']
                            exit_reason = "Stop Loss (Tick)"
                        elif price <= p['take_profit']:
                            closed = True
                            exit_price = p['take_profit']
                            exit_reason = "Take Profit (Tick)"

                    if closed:
                        # Process exit order
                        fee_rate = 0.001
                        slippage_rate = 0.0005

                        if p['type'] == 'long':
                            realized_exit = exit_price * (1.0 - slippage_rate)
                            cash_received = p['size'] * realized_exit
                            exit_fee = cash_received * fee_rate
                            final_cash = cash_received - exit_fee
                            self.cash += final_cash
                            net_pnl = final_cash - p['entry_cost']
                        else:
                            realized_exit = exit_price * (1.0 + slippage_rate)
                            cash_spent = p['size'] * realized_exit
                            exit_fee = cash_spent * fee_rate
                            net_pnl = p['entry_cost'] - (cash_spent + exit_fee)
                            self.cash = p['pre_trade_cash'] + net_pnl

                        self.trades.append({
                            'type': p['type'],
                            'entry_time': p['entry_time'].strftime("%Y-%m-%d %H:%M:%S"),
                            'exit_time': now_dt.strftime("%Y-%m-%d %H:%M:%S"),
                            'entry_price': p['entry_price'],
                            'exit_price': realized_exit,
                            'size': p['size'],
                            'net_pnl': net_pnl,
                            'pnl_pc': (net_pnl / p['entry_cost']) * 100,
                            'exit_reason': exit_reason
                        })
                        self.log(f"🔴 CLOSED {p['type'].upper()} position for {self.symbol} at ${realized_exit:,.2f} via {exit_reason}. Net PnL: ${net_pnl:+.2f} ({net_pnl/p['entry_cost']*100:+.2f}%)")
                        self.position = None

                # B. Poll for candle close to run strategy evaluation
                new_df = self.data_manager.fetch_live_ohlcv(self.symbol, self.timeframe, limit=200)
                if new_df is not None and len(new_df) >= 100:
                    new_last_ts = new_df.index[-1]
                    if new_last_ts > self.last_candle_timestamp:
                        # New candle has closed!
                        self.log(f"🕯️ New candle closed: {new_last_ts}. Recalculating indicators...")
                        df = self.strategy.calculate_indicators(new_df)
                        self.last_candle_timestamp = new_last_ts

                        # Generate signal for the last completed candle (index -2, as index -1 is the current unclosed candle)
                        current_idx = len(df) - 2
                        sig = self.strategy.generate_signal(df, current_idx)

                        # If no position, evaluate entry signal
                        if self.position is None and sig != 0:
                            fee_rate = 0.001
                            slippage_rate = 0.0005
                            c_price = df['close'].iloc[current_idx]
                            atr = df['atr'].iloc[current_idx] if 'atr' in df.columns else c_price * 0.015
                            sl_dist = self.strategy.atr_multiplier * atr

                            if sig == 1:
                                entry_p = c_price * (1.0 + slippage_rate)
                                sl = entry_p - sl_dist
                                tp = entry_p + (sl_dist * 2.5)

                                # Size based on risk
                                eq = self.get_equity(entry_p)
                                risk_amt = eq * self.strategy.risk_pc
                                pos_size = risk_amt / sl_dist

                                # Check capital
                                entry_cost = pos_size * entry_p
                                entry_fee = entry_cost * fee_rate
                                total_outflow = entry_cost + entry_fee

                                if total_outflow > self.cash:
                                    pos_size = (self.cash * 0.95) / (entry_p * (1.0 + fee_rate))
                                    entry_cost = pos_size * entry_p
                                    entry_fee = entry_cost * fee_rate
                                    total_outflow = entry_cost + entry_fee

                                if pos_size > 0 and total_outflow <= self.cash:
                                    self.cash -= total_outflow
                                    self.position = {
                                        'type': 'long',
                                        'entry_price': entry_p,
                                        'size': pos_size,
                                        'stop_loss': sl,
                                        'take_profit': tp,
                                        'entry_time': now_dt,
                                        'entry_cost': total_outflow,
                                        'entry_fee': entry_fee,
                                        'highest_price': entry_p
                                    }
                                    self.log(f"🟢 ENTERED LONG position for {self.symbol} at ${entry_p:,.2f}. SL: ${sl:,.2f}, TP: ${tp:,.2f}, Size: {pos_size:.4f} units.")

                            elif sig == -1:
                                entry_p = c_price * (1.0 - slippage_rate)
                                sl = entry_p + sl_dist
                                tp = entry_p - (sl_dist * 2.5)

                                eq = self.get_equity(entry_p)
                                risk_amt = eq * self.strategy.risk_pc
                                pos_size = risk_amt / sl_dist

                                entry_cost = pos_size * entry_p
                                entry_fee = entry_cost * fee_rate

                                if entry_cost + entry_fee > self.cash:
                                    pos_size = (self.cash * 0.95) / (entry_p * (1.0 + fee_rate))
                                    entry_cost = pos_size * entry_p
                                    entry_fee = entry_cost * fee_rate

                                if pos_size > 0 and (entry_cost + entry_fee) <= self.cash:
                                    self.cash -= entry_fee
                                    self.position = {
                                        'type': 'short',
                                        'entry_price': entry_p,
                                        'size': pos_size,
                                        'stop_loss': sl,
                                        'take_profit': tp,
                                        'entry_time': now_dt,
                                        'entry_cost': entry_cost,
                                        'entry_fee': entry_fee,
                                        'lowest_price': entry_p,
                                        'pre_trade_cash': self.cash + entry_fee # Cash before short fees/margin
                                    }
                                    self.log(f"🟢 ENTERED SHORT position for {self.symbol} at ${entry_p:,.2f}. SL: ${sl:,.2f}, TP: ${tp:,.2f}, Size: {pos_size:.4f} units.")

                # C. Record equity state
                current_eq = self.get_equity(price)
                self.equity_history.append({
                    'timestamp': now_dt,
                    'equity': current_eq,
                    'price': price
                })

                # Keep equity history capped
                if len(self.equity_history) > 1000:
                    self.equity_history.pop(0)

                # D. Wait 3 seconds before next tick check
                await asyncio.sleep(3)

        except asyncio.CancelledError:
            self.log("Forward Testing thread cancelled.")
        except Exception as e:
            self.log(f"CRITICAL ERROR in Forward Testing loop: {e}")
            self.status = "ERROR"

    def get_status(self):
        """
        Returns full live status summary.
        """
        ticker = self.data_manager.fetch_ticker(self.symbol)
        try:
            price = _positive_float(ticker.get('last'), "ticker price") \
                if isinstance(ticker, dict) else 0.0
        except ValueError:
            price = 0.0

        current_equity = self.get_equity(price) if price else self.cash
        net_profit = current_equity - self.initial_capital
        net_profit_pc = (net_profit / self.initial_capital) * 100

        # Calculate win rate
        total_trades = len(self.trades)
        wins = sum(1 for t in self.trades if t['net_pnl'] > 0)
        win_rate = (wins / total_trades * 100) if total_trades > 0 else 0.0

        position_data = None
        if self.position:
            p = self.position
            # Calculate current unrealized PnL
            if p['type'] == 'long':
                unrealized = (price - p['entry_price']) * p['size']
            else:
                unrealized = (p['entry_price'] - price) * p['size']
            unrealized_pc = (unrealized / p['entry_cost']) * 100

            position_data = {
                'type': p['type'],
                'entry_price': p['entry_price'],
                'size': p['size'],
                'stop_loss': p['stop_loss'],
                'take_profit': p['take_profit'],
                'entry_time': p['entry_time'].strftime("%Y-%m-%d %H:%M:%S"),
                'unrealized_pnl_usd': unrealized,
                'unrealized_pnl_pc': unrealized_pc
            }

        equity_chart = [{'time': int(h['timestamp'].timestamp()), 'value': float(h['equity'])} for h in self.equity_history]
        price_chart = [{'time': int(h['timestamp'].timestamp()), 'value': float(h['price'])} for h in self.equity_history]

        return {
            'symbol': self.symbol,
            'timeframe': self.timeframe,
            'status': self.status,
            'metrics': {
                'initial_capital': float(self.initial_capital),
                'current_equity': float(current_equity),
                'net_profit_usd': float(net_profit),
                'net_profit_pc': float(net_profit_pc),
                'total_trades': int(total_trades),
                'win_rate_pc': float(win_rate),
                'cash': float(self.cash),
                'current_price': float(price)
            },
            'position': position_data,
            'trades': self.trades,
            'logs': self.logs,
            'charts': {
                'equity': equity_chart,
                'price': price_chart
            }
        }
