import pandas as pd
import numpy as np
from datetime import datetime

OHLCV_COLUMNS = ["open", "high", "low", "close", "volume"]


def _finite_float(value, label, minimum, maximum=None, maximum_inclusive=True):
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a finite number")
    try:
        normalized = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a finite number") from exc
    if not np.isfinite(normalized) or normalized < minimum:
        raise ValueError(f"{label} must be at least {minimum}")
    if maximum is not None:
        invalid_maximum = normalized > maximum if maximum_inclusive else normalized >= maximum
        if invalid_maximum:
            operator = "at most" if maximum_inclusive else "less than"
            raise ValueError(f"{label} must be {operator} {maximum}")
    return normalized


def _validate_market_frame(df):
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError("market data must be a non-empty pandas DataFrame")
    missing = [column for column in OHLCV_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"market data missing OHLCV column(s): {missing}")
    if not isinstance(df.index, pd.DatetimeIndex) or df.index.isna().any():
        raise ValueError("market data contains invalid timestamps")
    if not df.index.is_monotonic_increasing or df.index.has_duplicates:
        raise ValueError("market data timestamps must be ordered and unique")
    values = df[OHLCV_COLUMNS].apply(pd.to_numeric, errors="coerce")
    prices = values[["open", "high", "low", "close"]]
    invalid = (
        ~np.isfinite(values).all(axis=1)
        | (prices <= 0).any(axis=1)
        | (values["volume"] < 0)
        | (values["high"] < prices[["open", "low", "close"]].max(axis=1))
        | (values["low"] > prices[["open", "high", "close"]].min(axis=1))
    )
    if invalid.any():
        raise ValueError(f"market data contains {int(invalid.sum())} invalid OHLCV row(s)")
    normalized = df.copy()
    normalized[OHLCV_COLUMNS] = values
    return normalized


class Backtester:
    """
    An event-driven backtesting engine that simulates trading.
    Tracks cash, positions, fees, slippage, trailing stops,
    and calculates premium performance metrics.
    """
    def __init__(self, 
                 initial_capital=10000.0, 
                 fee_rate=0.001,       # 0.1% spot fee (e.g. Binance maker/taker)
                 slippage_rate=0.0005,  # 0.05% slippage
                 risk_reward_ratio=2.5):
        self.initial_capital = _finite_float(initial_capital, "initial_capital", 0.0)
        if self.initial_capital == 0:
            raise ValueError("initial_capital must be positive")
        self.fee_rate = _finite_float(fee_rate, "fee_rate", 0.0, 1.0, False)
        self.slippage_rate = _finite_float(slippage_rate, "slippage_rate", 0.0, 1.0, False)
        self.risk_reward_ratio = _finite_float(risk_reward_ratio, "risk_reward_ratio", 0.0)
        if self.risk_reward_ratio == 0:
            raise ValueError("risk_reward_ratio must be positive")
        
        self.reset()

    def reset(self):
        self.cash = self.initial_capital
        self.position = None  # None or dict: {'type': 'long'|'short', 'entry_price': float, 'size': float, 'stop_loss': float, 'take_profit': float, 'entry_time': datetime, 'highest_price': float, 'lowest_price': float}
        self.equity_history = []
        self.trades = []      # list of closed trades dicts

    def run(self, df_with_indicators, strategy):
        """
        Runs the backtest simulation over a dataframe containing historical candles and indicators.
        """
        self.reset()

        # Make sure indicators are calculated
        df = strategy.calculate_indicators(_validate_market_frame(df_with_indicators))
        
        timestamps = df.index
        opens = df['open'].values
        highs = df['high'].values
        lows = df['low'].values
        closes = df['close'].values
        atrs = df['atr'].values if 'atr' in df.columns else np.zeros(len(df))
        
        n_bars = len(df)
        
        for i in range(n_bars):
            t = timestamps[i]
            o = opens[i]
            h = highs[i]
            l = lows[i]
            c = closes[i]
            atr = atrs[i]
            
            # 1. Update active position & check exits
            if self.position is not None:
                p = self.position
                closed = False
                exit_price = 0
                exit_reason = ""
                
                if p['type'] == 'long':
                    # Update highest price observed for trailing stop
                    if c > p['highest_price']:
                        p['highest_price'] = c
                        # Dynamic trailing stop-loss update
                        new_sl = c - (strategy.atr_multiplier * atr)
                        if new_sl > p['stop_loss']:
                            p['stop_loss'] = new_sl
                            
                    # Check Stop-Loss hit
                    # We check if low is below stop loss. To be conservative, we fill at stop loss price (or open if open gaps below stop loss).
                    if l <= p['stop_loss']:
                        closed = True
                        exit_price = min(o, p['stop_loss'])
                        exit_reason = "Stop Loss"
                    # Check Take-Profit hit
                    elif h >= p['take_profit']:
                        closed = True
                        exit_price = max(o, p['take_profit'])
                        exit_reason = "Take Profit"
                    # Check opposite strategy signal
                    else:
                        sig = strategy.generate_signal(df, i)
                        if sig == -1 or (strategy.ema_fast_period and df.iloc[i]['ema_fast'] < df.iloc[i]['ema_slow']):
                            # Optional: close long on fast EMA crossing under slow EMA
                            closed = True
                            exit_price = c
                            exit_reason = "Trend Reversal"
                            
                elif p['type'] == 'short':
                    # Update lowest price observed for trailing stop
                    if c < p['lowest_price']:
                        p['lowest_price'] = c
                        new_sl = c + (strategy.atr_multiplier * atr)
                        if new_sl < p['stop_loss']:
                            p['stop_loss'] = new_sl
                            
                    # Check Stop-Loss hit
                    if h >= p['stop_loss']:
                        closed = True
                        exit_price = max(o, p['stop_loss'])
                        exit_reason = "Stop Loss"
                    # Check Take-Profit hit
                    elif l <= p['take_profit']:
                        closed = True
                        exit_price = min(o, p['take_profit'])
                        exit_reason = "Take Profit"
                    # Check opposite strategy signal
                    else:
                        sig = strategy.generate_signal(df, i)
                        if sig == 1 or (strategy.ema_fast_period and df.iloc[i]['ema_fast'] > df.iloc[i]['ema_slow']):
                            closed = True
                            exit_price = c
                            exit_reason = "Trend Reversal"
                            
                # Handle trade closing
                if closed:
                    # Apply slippage & fees to exit
                    if p['type'] == 'long':
                        realized_exit = exit_price * (1.0 - self.slippage_rate)
                        gross_pnl = (realized_exit - p['entry_price']) * p['size']
                    else:
                        realized_exit = exit_price * (1.0 + self.slippage_rate)
                        gross_pnl = (p['entry_price'] - realized_exit) * p['size']
                        
                    fee = realized_exit * p['size'] * self.fee_rate
                    net_pnl = gross_pnl - fee
                    
                    if p['type'] == 'long':
                        cash_received = p['size'] * realized_exit
                        exit_fee = cash_received * self.fee_rate
                        final_cash_from_exit = cash_received - exit_fee
                        self.cash += final_cash_from_exit
                        net_pnl = final_cash_from_exit - p['entry_cost']
                    else: # short
                        # Short entry: we sold and got cash (borrowed asset).
                        # Short exit: we buy asset back to return it.
                        cash_spent_to_buy = p['size'] * realized_exit
                        exit_fee = cash_spent_to_buy * self.fee_rate
                        final_cash_from_exit = cash_spent_to_buy + exit_fee
                        net_pnl = p['entry_cost'] - final_cash_from_exit
                        self.cash = p['pre_trade_cash'] + net_pnl
                        
                    trade_duration = t - p['entry_time']
                    pnl_pc = (net_pnl / p['entry_cost']) * 100 if p['type'] == 'long' else (net_pnl / p['entry_cost']) * 100
                    
                    self.trades.append({
                        'type': p['type'],
                        'entry_time': p['entry_time'].strftime("%Y-%m-%d %H:%M:%S"),
                        'exit_time': t.strftime("%Y-%m-%d %H:%M:%S"),
                        'entry_price': p['entry_price'],
                        'exit_price': realized_exit,
                        'size': p['size'],
                        'gross_pnl': gross_pnl,
                        'fee': p['entry_fee'] + (exit_fee if p['type'] == 'long' else exit_fee),
                        'net_pnl': net_pnl,
                        'pnl_pc': pnl_pc,
                        'exit_reason': exit_reason,
                        'duration_seconds': int(trade_duration.total_seconds())
                    })
                    self.position = None
            
            # 2. Check entries if no position
            else:
                sig = strategy.generate_signal(df, i)
                if sig != 0:
                    # Check ATR for stop-loss distance
                    # If atr is 0 or NaN, use 1.5% of price
                    sig_atr = atr if (atr > 0 and not np.isnan(atr)) else c * 0.015
                    sl_dist = strategy.atr_multiplier * sig_atr
                    
                    if sig == 1: # Buy / Long
                        entry_price = c * (1.0 + self.slippage_rate)
                        sl_price = entry_price - sl_dist
                        tp_price = entry_price + (sl_dist * self.risk_reward_ratio)
                        
                        # Position Sizing based on risk percentage
                        current_equity = self.get_current_equity(c)
                        risk_amt = current_equity * strategy.risk_pc
                        pos_size = risk_amt / sl_dist
                        
                        # Capital constraint: cost must not exceed cash
                        entry_cost = pos_size * entry_price
                        entry_fee = entry_cost * self.fee_rate
                        total_outflow = entry_cost + entry_fee
                        
                        if total_outflow > self.cash:
                            # Scale down position size
                            pos_size = (self.cash * 0.95) / (entry_price * (1.0 + self.fee_rate))
                            entry_cost = pos_size * entry_price
                            entry_fee = entry_cost * self.fee_rate
                            total_outflow = entry_cost + entry_fee
                            
                        if pos_size > 0 and total_outflow <= self.cash:
                            self.cash -= total_outflow
                            self.position = {
                                'type': 'long',
                                'entry_price': entry_price,
                                'size': pos_size,
                                'stop_loss': sl_price,
                                'take_profit': tp_price,
                                'entry_time': t,
                                'entry_cost': total_outflow,
                                'entry_fee': entry_fee,
                                'highest_price': entry_price
                            }
                            
                    elif sig == -1 and strategy.enable_shorting: # Short / Sell
                        entry_price = c * (1.0 - self.slippage_rate)
                        sl_price = entry_price + sl_dist
                        tp_price = entry_price - (sl_dist * self.risk_reward_ratio)
                        
                        # Position Sizing
                        current_equity = self.get_current_equity(c)
                        risk_amt = current_equity * strategy.risk_pc
                        pos_size = risk_amt / sl_dist
                        
                        # Short entry margin sizing
                        entry_cost = pos_size * entry_price
                        entry_fee = entry_cost * self.fee_rate
                        total_outflow = entry_fee # For shorting, cash outflow is fee and margin. We require cash to cover cost.
                        
                        if entry_cost + entry_fee > self.cash:
                            pos_size = (self.cash * 0.95) / (entry_price * (1.0 + self.fee_rate))
                            entry_cost = pos_size * entry_price
                            entry_fee = entry_cost * self.fee_rate
                            
                        if pos_size > 0 and (entry_cost + entry_fee) <= self.cash:
                            self.position = {
                                'type': 'short',
                                'entry_price': entry_price,
                                'size': pos_size,
                                'stop_loss': sl_price,
                                'take_profit': tp_price,
                                'entry_time': t,
                                'entry_cost': entry_cost, # Cost of the assets sold short
                                'entry_fee': entry_fee,
                                'lowest_price': entry_price,
                                'pre_trade_cash': self.cash
                            }
                            # Shorting bookkeeping: cash does not drop by entry_cost, cash is unchanged except fees are deducted.
                            # But we earmark cash for margin. To make it simple:
                            self.cash -= entry_fee # deduct entry fee
            
            # 3. Track Equity History
            current_eq = self.get_current_equity(c)
            self.equity_history.append({
                'timestamp': t,
                'equity': current_eq,
                'cash': self.cash,
                'price': c
            })
            
        # Compile results
        return self.calculate_performance_metrics()

    def get_current_equity(self, current_price):
        """
        Calculates the active portfolio equity based on current price.
        """
        if self.position is None:
            return self.cash
            
        p = self.position
        if p['type'] == 'long':
            pos_val = p['size'] * current_price
            return self.cash + pos_val
        else: # short
            # Short value: we borrowed and sold at entry_price, now we buy back at current_price.
            # PnL = (entry_price - current_price) * size
            pnl = (p['entry_price'] - current_price) * p['size']
            return p['pre_trade_cash'] + pnl - p['entry_fee']

    def calculate_performance_metrics(self):
        """
        Calculates detailed backtest stats.
        """
        if not self.equity_history:
            return {}
            
        eq_df = pd.DataFrame(self.equity_history)
        eq_df.set_index('timestamp', inplace=True)
        
        final_equity = eq_df['equity'].iloc[-1]
        peak_equity = eq_df['equity'].cummax()
        drawdowns = (peak_equity - eq_df['equity']) / peak_equity
        max_dd = drawdowns.max()
        
        total_return_pc = ((final_equity - self.initial_capital) / self.initial_capital) * 100
        
        # Calculate Sharpe and Sortino ratios
        # Resample to daily to get daily returns for standardized Sharpe
        daily_eq = eq_df['equity'].resample('1D').last().ffill()
        daily_returns = daily_eq.pct_change().dropna()
        
        sharpe_ratio = 0.0
        sortino_ratio = 0.0
        if len(daily_returns) > 1 and daily_returns.std() > 0:
            # Assuming 0% risk-free rate, annualized for crypto (365 days)
            sharpe_ratio = (daily_returns.mean() / daily_returns.std()) * np.sqrt(365)
            
            # Sortino ratio: downside deviation
            downside_returns = daily_returns[daily_returns < 0]
            if len(downside_returns) > 0 and downside_returns.std() > 0:
                sortino_ratio = (daily_returns.mean() / downside_returns.std()) * np.sqrt(365)
                
        # Trade statistics
        trades_df = pd.DataFrame(self.trades)
        total_trades = len(self.trades)
        win_rate = 0.0
        profit_factor = 0.0
        avg_trade_pnl = 0.0
        avg_duration = 0
        total_fees = 0.0
        
        if total_trades > 0:
            profitable_trades = trades_df[trades_df['net_pnl'] > 0]
            unprofitable_trades = trades_df[trades_df['net_pnl'] <= 0]
            
            win_rate = (len(profitable_trades) / total_trades) * 100
            avg_trade_pnl = trades_df['net_pnl'].mean()
            avg_duration = int(trades_df['duration_seconds'].mean())
            total_fees = trades_df['fee'].sum()
            
            gross_profits = profitable_trades['net_pnl'].sum()
            gross_losses = abs(unprofitable_trades['net_pnl'].sum())
            
            if gross_losses > 0:
                profit_factor = gross_profits / gross_losses
            else:
                profit_factor = gross_profits if gross_profits > 0 else 1.0
                
        # Recovery Factor = Net Profit USD / Max Drawdown USD
        max_dd_usd = (peak_equity - eq_df['equity']).max()
        recovery_factor = 0.0
        if max_dd_usd > 0:
            recovery_factor = (final_equity - self.initial_capital) / max_dd_usd
            
        # Drawdown curve for UI
        eq_df['drawdown'] = drawdowns * 100
        
        # Prepare charts data
        equity_chart = [{'time': int(t.timestamp()), 'value': float(v)} for t, v in eq_df['equity'].items()]
        drawdown_chart = [{'time': int(t.timestamp()), 'value': float(v)} for t, v in eq_df['drawdown'].items()]
        price_chart = [{'time': int(t.timestamp()), 'value': float(v)} for t, v in eq_df['price'].items()]
        
        return {
            'metrics': {
                'initial_capital': float(self.initial_capital),
                'final_equity': float(final_equity),
                'net_profit_usd': float(final_equity - self.initial_capital),
                'net_profit_pc': float(total_return_pc),
                'max_drawdown_pc': float(max_dd * 100),
                'max_drawdown_usd': float(max_dd_usd),
                'sharpe_ratio': float(sharpe_ratio),
                'sortino_ratio': float(sortino_ratio),
                'recovery_factor': float(recovery_factor),
                'total_trades': int(total_trades),
                'win_rate_pc': float(win_rate),
                'profit_factor': float(profit_factor),
                'avg_trade_pnl_usd': float(avg_trade_pnl),
                'avg_trade_duration_seconds': int(avg_duration),
                'total_fees_usd': float(total_fees)
            },
            'trades': self.trades,
            'charts': {
                'equity': equity_chart,
                'drawdown': drawdown_chart,
                'price': price_chart
            }
        }
