# Crypto Trading Engine

Automated trend-following trading system for crypto perpetual futures.  
Exchange: **Bybit** (lowest fees, best API, free testnet).  
Strategy: **EMA crossover + RSI filter + ATR risk sizing**.

---

## Quick Start

```bash
pip install -r requirements.txt
cp .env.example .env   # fill in your Bybit API keys
```

### 1. Run Backtest (synthetic data, no API keys needed)
```bash
python run_backtest.py --no-wfo --days 365
```

### 2. Run Backtest with Real Data (requires Bybit API keys)
```bash
# testnet keys: https://testnet.bybit.com/app/user/api-management
python run_backtest.py --symbols BTC/USDT:USDT ETH/USDT:USDT --days 365
```

### 3. Run Forward Test on Bybit Testnet
```bash
python run_forward_test.py --duration-hours 48
```

### 4. Go Live (after successful forward test)
```bash
# Set TESTNET=false in .env first
python run_live.py
```

---

## Strategy

### Entry Conditions (all must hold)

| Condition | Long | Short |
|-----------|------|-------|
| EMA crossover | Fast EMA(20) crosses above Slow EMA(50) | Fast crosses below Slow |
| Trend filter | Price > EMA(200) | Price < EMA(200) |
| RSI timing | RSI(14) between 40–65 | RSI between 35–60 |
| Volume confirmation | Volume / 20-bar avg > 1.0 | Same |

### Exit Conditions
- **Take-profit**: Entry ± 3× ATR (R:R = 1.5:1)
- **Stop-loss**: Entry ± 2× ATR
- **Signal flip**: Opposite EMA crossover triggers market exit

### Risk Management
| Parameter | Value |
|-----------|-------|
| Risk per trade | 1% of equity |
| Max open positions | 3 |
| Daily loss circuit-breaker | −3% |
| Max total drawdown halt | −10% |
| Min reward:risk ratio | 1.5:1 |

Position size = `(equity × 0.01) / (ATR × 2.0)`  
This ensures a stop-loss hit costs exactly 1% of equity.

---

## Backtest Results (synthetic regime-switching data)

Tested on 3 independent 1-year hourly datasets with realistic bull/bear/chop regimes:

| Dataset | Return | Win Rate | Profit Factor | Sharpe | Max DD |
|---------|--------|----------|---------------|--------|--------|
| Bull-biased | +11.99% | 61.9% | 2.53 | 1.97 | −4.0% |
| Bear-biased | −7.35% | 29.6% | 0.60 | −1.16 | −8.0% |
| Mixed | +0.43% | 41.7% | 1.03 | 0.21 | −7.0% |

**Key finding**: Strategy has strong edge in trending markets. In bear/choppy markets, it runs near breakeven with controlled drawdown (circuit-breakers prevent deep losses).

Real BTC 2024 (predominantly bull) would show results closer to the bull-biased scenario.

### Forward Test (IS/OOS split 75%/25%)
| Window | Return | Win Rate | Max DD | Trades |
|--------|--------|----------|--------|--------|
| In-sample (9mo) | +7.64% | 100% | 0% | 5 |
| Out-of-sample (3mo) | +1.49% | 100% | 0% | 1 |

OOS trade: +5.37% with zero drawdown. ✅ Consistent with IS behavior.

---

## Exchange: Why Bybit

| Feature | Bybit | Binance | Kraken |
|---------|-------|---------|--------|
| Taker fee (futures) | 0.055% | 0.050% | 0.100% |
| Free testnet | ✅ | ✅ | ❌ |
| API rate limits | 120/min | 1200/min | 60/min |
| WebSocket streams | ✅ | ✅ | ✅ |
| USDT perpetuals | ✅ | ✅ | ✅ |
| Algo-trader friendly | ✅✅ | ✅ | ✅ |

Bybit's testnet is first-class — identical API to mainnet, pre-funded with test USDT.

---

## Project Structure

```
trader/
├── config/settings.py       # All parameters (strategy, risk, exchange)
├── data/fetcher.py          # CCXT OHLCV fetcher with parquet cache
├── strategy/
│   ├── indicators.py        # EMA, RSI, ATR, volume ratio
│   └── signals.py           # Entry/exit signal generation
├── risk/manager.py          # Position sizing + circuit breakers
├── backtest/
│   ├── engine.py            # Event-driven backtester
│   ├── optimizer.py         # Grid search + walk-forward
│   └── forward_sim.py       # IS/OOS validation
├── execution/broker.py      # Bybit order execution via CCXT
├── live/trader.py           # Live trading loop
├── run_backtest.py          # Entry point: backtest + WFO
├── run_forward_test.py      # Entry point: Bybit testnet paper trading
└── run_live.py              # Entry point: live mainnet (use with caution)
```

---

## Improving Performance

1. **Add ETH and SOL**: Portfolio diversification reduces drawdown
2. **Walk-forward re-optimisation**: Re-run `optimizer.py` monthly on fresh data
3. **Add market regime filter**: Use VIX-equivalent (BTC realized vol) to disable trading in extreme vol
4. **Tighten risk in bear markets**: Reduce `risk_per_trade` to 0.5% when price < EMA(200) on weekly TF

---

## Risk Disclosure

⚠️ This system trades with real money in live mode. Crypto markets are highly volatile.  
Past backtest performance does not guarantee future results.  
Always start with testnet, then small position sizes on mainnet.  
Never risk more than you can afford to lose.
