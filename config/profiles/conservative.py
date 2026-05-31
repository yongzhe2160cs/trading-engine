"""
Conservative profile — capital preservation over participation.

Lower volatility target, shorter trend lookback, tighter stops and per-trade
risk, and earlier circuit breakers. Suited to live capital where a shallow
drawdown matters more than capturing every trend.
"""

DESCRIPTION = "Lower vol target, shorter lookback, tighter stops and risk limits."

# StrategyParams overrides (signal/exit engine)
STRATEGY = {
    "atr_sl_mult": 1.5,  # tighter stop (default 2.0)
    "atr_tp_mult": 2.5,  # keep R:R > 1 with the tighter stop
    "atr_sl_lo_mult": 1.0,  # adaptive-stop low-vol leg, < atr_sl_mult
    "atr_sl_hi_mult": 2.0,  # adaptive-stop high-vol leg, > atr_sl_mult
    "vol_filter_pct": 0.70,  # block entries in the top 30% of ATR (default 0.80)
}

# RiskParams overrides (sizing & circuit breakers)
RISK = {
    "risk_per_trade": 0.005,  # 0.5% per trade (default 1%)
    "max_open_trades": 2,  # fewer concurrent positions (default 3)
    "max_daily_loss": 0.02,  # halt at -2% daily (default -3%)
    "max_total_dd": 0.07,  # halt at 7% drawdown (default 10%)
    "max_portfolio_heat": 0.02,  # cap total open risk at 2% (default 3%)
}

# TSMOM_DEPLOY_PARAMS overrides (the live momentum book)
TSMOM = {
    "lookback": 504,  # shorter trend window, 21d on 1h (default 720)
    "target_vol": 0.10,  # half the default 0.20 annualised vol target
    "max_leverage": 0.5,  # cap weight at 0.5x (default 1.0)
}

# Module-global overrides (config.settings)
EXECUTION = {
    "ORDER_TYPE": "limit",  # passive entries to reduce slippage/fees
}
