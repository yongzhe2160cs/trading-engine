"""
Aggressive profile — participation over capital preservation.

Higher volatility target, longer trend lookback, wider stops and larger
per-trade risk, with looser circuit breakers. Captures more of a sustained
trend at the cost of deeper interim drawdowns. Backtest/paper use; size down
before pointing it at live capital.
"""

DESCRIPTION = "Higher vol target, longer lookback, wider stops and risk limits."

# StrategyParams overrides (signal/exit engine)
STRATEGY = {
    "atr_sl_mult": 2.5,  # wider stop, more room before being shaken out (default 2.0)
    "atr_tp_mult": 4.0,  # keep R:R > 1 with the wider stop
    "atr_sl_lo_mult": 1.5,  # adaptive-stop low-vol leg, < atr_sl_mult
    "atr_sl_hi_mult": 3.5,  # adaptive-stop high-vol leg, > atr_sl_mult
    "vol_filter_pct": 0.90,  # only block the most extreme 10% of ATR (default 0.80)
}

# RiskParams overrides (sizing & circuit breakers)
RISK = {
    "risk_per_trade": 0.02,  # 2% per trade (default 1%)
    "max_open_trades": 3,  # full BTC/ETH/SOL book concurrently
    "max_daily_loss": 0.05,  # halt at -5% daily (default -3%)
    "max_total_dd": 0.15,  # tolerate 15% drawdown (default 10%)
    "max_portfolio_heat": 0.05,  # allow 5% total open risk (default 3%)
}

# TSMOM_DEPLOY_PARAMS overrides (the live momentum book)
TSMOM = {
    "lookback": 1080,  # longer trend window, 45d on 1h (default 720)
    "target_vol": 0.30,  # 1.5x the default 0.20 annualised vol target
    "max_leverage": 1.5,  # allow up to 1.5x weight (default 1.0)
}

# Module-global overrides (config.settings)
EXECUTION: dict = {}
