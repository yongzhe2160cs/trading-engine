"""
Testnet profile — tiny position sizes for safe end-to-end validation.

Forces ``TESTNET`` on and shrinks every sizing knob so a full live-path dry
run (order placement, reconciliation, metrics, alerts) can be exercised
against the Bybit testnet without meaningful notional at stake.
"""

DESCRIPTION = "Tiny position sizes on testnet for safe end-to-end validation."

# StrategyParams overrides (signal/exit engine) — conservative stops, same as live.
STRATEGY = {
    "atr_sl_mult": 1.5,
    "atr_tp_mult": 2.5,
    "atr_sl_lo_mult": 1.0,
    "atr_sl_hi_mult": 2.0,
}

# RiskParams overrides — minimal exposure.
RISK = {
    "risk_per_trade": 0.002,  # 0.2% per trade — just enough to place an order
    "max_open_trades": 1,  # one position at a time on testnet
    "max_daily_loss": 0.02,
    "max_total_dd": 0.05,
    "max_portfolio_heat": 0.01,
}

# TSMOM_DEPLOY_PARAMS overrides — tiny target vol / leverage so notional stays small.
TSMOM = {
    "target_vol": 0.05,
    "max_leverage": 0.25,
}

# Module-global overrides — pin to testnet regardless of the .env TESTNET flag.
EXECUTION = {
    "TESTNET": True,
}
