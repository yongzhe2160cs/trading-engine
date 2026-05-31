"""
Central configuration for the trading engine.
Copy .env.example to .env and fill in your Bybit API keys.
"""

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).parent.parent

# ---------------------------------------------------------------------------
# Exchange
# ---------------------------------------------------------------------------
EXCHANGE_ID = "bybit"
API_KEY = os.getenv("BYBIT_API_KEY", "")
API_SECRET = os.getenv("BYBIT_API_SECRET", "")
TESTNET = os.getenv("TESTNET", "true").lower() == "true"

# ---------------------------------------------------------------------------
# Universe
# ---------------------------------------------------------------------------
SYMBOLS = ["BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT"]
TIMEFRAME = "1h"  # primary candle TF
HIGHER_TF = "4h"  # higher-TF trend filter
LOOKBACK_DAYS = 365  # history to fetch for backtest


# Symbol-naming helpers. Cached OHLCV and most research scripts key the universe
# by a filesystem-safe form ("BTC_USDT_USDT", file BTC_USDT_USDT_1h.csv) rather
# than the ccxt form ("BTC/USDT:USDT"). Derive both from SYMBOLS so the universe
# is defined in exactly one place.
def to_cache_key(symbol: str) -> str:
    """ccxt symbol → cache/file key. 'BTC/USDT:USDT' → 'BTC_USDT_USDT'."""
    return symbol.replace("/", "_").replace(":", "_")


def base_asset(symbol: str) -> str:
    """Base-asset ticker from either symbol form. 'BTC/USDT:USDT' → 'BTC'."""
    return symbol.replace("/", "_").split("_")[0]


# Cache/file-key form of the traded universe (the "majors" book BTC/ETH/SOL).
MAJORS = [to_cache_key(s) for s in SYMBOLS]
# The SOL leg — the validated TSMOM edge (see analysis.tsmom_gate fold test).
SOL_KEY = to_cache_key("SOL/USDT:USDT")
# Base-asset ticker per cache key, e.g. {"BTC_USDT_USDT": "BTC", ...}.
BASE_ASSETS = {key: base_asset(key) for key in MAJORS}
# Deribit DVOL implied vol is published for BTC and ETH only (no SOL series), so
# the IV overlay maps only those legs to their DVOL ticker.
DVOL_AVAILABLE = ("BTC", "ETH")
DVOL_BASE_ASSETS = {k: v for k, v in BASE_ASSETS.items() if v in DVOL_AVAILABLE}
# Default benchmark symbol for relative-performance studies (ccxt form).
BENCHMARK_SYMBOL = SYMBOLS[0]


# ---------------------------------------------------------------------------
# Strategy parameters (tuned via walk-forward optimisation)
# ---------------------------------------------------------------------------
@dataclass
class StrategyParams:
    ema_fast: int = 20
    ema_slow: int = 50
    ema_trend: int = 200  # higher-TF trend filter (only go long above, short below)
    rsi_period: int = 14
    rsi_ob: float = 65  # overbought — avoid longs above
    rsi_os: float = 35  # oversold   — avoid shorts below
    atr_period: int = 14
    atr_sl_mult: float = 2.0  # stop-loss = entry ± atr_sl_mult * ATR
    atr_tp_mult: float = 3.0  # take-profit = entry ± atr_tp_mult * ATR (R:R = 1.5)
    volume_ma: int = 20  # volume confirmation period
    # ADX trend-strength filter
    htf_adx: bool = False  # compute ADX on resampled HTF (smoother, less noise)
    adx_period: int = 14
    adx_threshold: float = 25.0  # only trade when ADX > this (trending market)
    adx_filter: bool = True  # set False to disable
    adx_strong_mult: float = 0.8  # ADX * mult = "strong trend" threshold for RSI relaxation
    # effective threshold = 25 * 0.8 = 20; sweep shows this optimal
    # RSI regime adaptation: relax OB/OS thresholds in strongly trending markets
    rsi_ob_trending: float = 75.0  # RSI OB threshold when ADX > adx_threshold * adx_strong_mult
    rsi_os_trending: float = 25.0  # RSI OS threshold in strong trend
    # Multi-timeframe trend filter
    htf_resample: str = "4h"  # resample timeframe for ema_trend ("" = use 1h)
    # Trailing stop
    trail_enable: bool = True
    trail_be_r: float = 2.0  # move SL to breakeven after 2R of unrealised profit (WFO result)
    trail_atr_mult: float = 1.0  # once BE triggered, trail SL at 1*ATR from best price (WFO result)
    # Volatility percentile filter: skip entries during peak-ATR periods
    vol_filter: bool = True
    vol_filter_pct: float = 0.80  # block entries when ATR/price is in top 20%
    vol_filter_lookback: int = 200  # rolling window for percentile rank
    # Adaptive ATR stop multiplier: widen/tighten based on vol regime
    atr_sl_adaptive: bool = True
    atr_sl_lo_pct: float = 0.33  # below this vol rank → tight stop
    atr_sl_hi_pct: float = 0.67  # above this vol rank → wide stop
    atr_sl_lo_mult: float = 1.5  # SL multiplier in low-vol regime
    atr_sl_hi_mult: float = 2.5  # SL multiplier in high-vol regime
    # (atr_sl_mult is used in the middle regime and as the TP reference ratio)
    # Trend consensus regime filter (effective on real trending markets; off by default
    # because GBM synthetic data lacks persistent regimes and it reduces Sharpe there)
    regime_filter: bool = False
    regime_lookback: int = 48  # bars for regime determination (48h = 2 days)
    regime_consensus: float = 0.80  # fraction of lookback bars that must agree on direction
    # Minimum net-edge filter: skip entries whose take-profit move is too small
    # to clear round-trip trading costs (fees + slippage). Every round trip costs
    # ~2×taker + 2×slippage ≈ 12 bps of notional; a low-vol trade with a tiny TP
    # target has negative expectancy before it starts.
    min_edge_filter: bool = True
    min_edge_cost_mult: float = 6.0  # TP move must be ≥ this × round-trip cost
    est_round_trip_cost_bps: float = 12.0  # estimate: 2×5.5 taker + 2×0.5 slippage
    # Max-hold time stop: force-close a position open longer than this many
    # bars (0 = disabled). Frees idle capital and caps exposure to tail moves
    # while sitting in a stale trade.
    max_hold_bars: int = 0
    # Re-entry cooldown: bars to wait after a trade closes before entering again
    cooldown_bars: int = 2  # 0 = no cooldown; sweep shows 2 maximises Sharpe
    # Directional bias: crypto carries a structural long drift and shorts pay
    # funding while fighting it. Real-data breakdown (5.4y BTC/ETH/SOL) shows
    # shorts net-negative on BTC (-635) and catastrophic on SOL (-953); long-only
    # is far more robust in aggregate (+999 vs -276). Default long-only.
    long_only: bool = True  # ignore short signals
    short_only: bool = False  # ignore long signals (for completeness/testing)
    # Entry mode: "cross" fires only on the EMA-crossover bar (event-driven);
    # "state" fires on any bar where the trend regime holds (fast>slow for longs)
    # while flat. Real-data diagnosis showed "cross" massively under-participates
    # in established trends (re-enters only on a fresh cross, ~444 in 5.4y); the
    # engine holds one position per symbol, so "state" simply re-enters after a
    # stop-out while the trend persists, capturing far more of the move.
    entry_mode: str = "cross"  # "cross" | "state"
    # Partial take-profit
    partial_tp_enable: bool = True
    partial_tp1_r: float = 1.5  # first exit at 1.5R (locks in 50% position)
    partial_tp1_pct: float = 0.5  # fraction to close at TP1
    partial_tp2_r: float = 2.0  # second exit at 2R — sweep shows this maximises TP2 reach


STRATEGY = StrategyParams()

# ---------------------------------------------------------------------------
# TSMOM deployable parameters (the validated survivor — see run_monthly_reopt.py)
# ---------------------------------------------------------------------------
# Single source of truth for the live TSMOM book. Every consumer
# (analysis.tsmom_gate, run_tsmom_holdout, the dashboard endpoints) builds its
# TsmomParams from it, so changing it here changes what the engine deploys.
#
# run_monthly_reopt.py rewrites the dict literal between the sentinel markers
# once a month when a new config clears OOS Sharpe > 0.5 and the deploy gate.
# KEEP THE MARKERS INTACT — the rewriter replaces that exact span.
# >>> TSMOM_REOPT_PARAMS_START
TSMOM_DEPLOY_PARAMS = {
    "lookback": 720,
    "vol_window": 336,
    "target_vol": 0.2,
    "max_leverage": 1.0,
    "rebalance": 24,
}
# <<< TSMOM_REOPT_PARAMS_END


# ---------------------------------------------------------------------------
# Risk management
# ---------------------------------------------------------------------------
@dataclass
class RiskParams:
    risk_per_trade: float = 0.01  # 1 % of equity per trade
    max_open_trades: int = 3  # concurrent positions across all symbols
    max_daily_loss: float = 0.03  # portfolio circuit-breaker: halt if daily PnL < -3 %
    max_total_dd: float = 0.10  # portfolio circuit-breaker: halt if drawdown > 10 %
    min_rrr: float = 1.5  # minimum risk-reward ratio to enter
    max_symbol_daily_loss: float = 0.02  # per-symbol: block new entries if symbol lost > 2 % today
    corr_discount: float = 0.50  # reduce size by this fraction when a correlated asset is open
    max_portfolio_heat: float = 0.03  # max total open risk (sum sl_dist*size / equity)
    max_consec_losses: int = 4  # pause after N consecutive losses (0 = disabled)
    consec_loss_cooldown: int = 168  # bars to wait after hitting the limit (168 = 7 days on 1h)
    adx_size_scale: bool = True  # scale position size proportionally to ADX strength
    adx_size_scale_max: float = 1.50  # cap: at most 1.5× normal size (at ADX = 2× threshold)
    adx_threshold_ref: float = (
        25.0  # ADX reference for scaling (mirrors StrategyParams.adx_threshold)
    )

    # ------------------------------------------------------------------
    # Dynamic-risk overlays (feature/dynamic-risk). All OFF by default so
    # the baseline engine behaviour is unchanged; enabled per-run to compare.
    # ------------------------------------------------------------------
    # 1. Portfolio Value-at-Risk constraint (historical simulation).
    # If the estimated 1-day VaR of the book exceeds var_limit (as a fraction
    # of equity), scale ALL new position sizes down proportionally so the
    # projected VaR is brought back to the limit.
    var_enable: bool = False
    var_limit: float = 0.04  # max tolerated 1-day VaR (4% of equity)
    var_confidence: float = 0.95  # historical-sim confidence level
    var_window: int = 252  # rolling lookback in DAILY observations
    # 2. Drawdown-based de-risking (graduated, with high-water-mark reset).
    # >dd_soft drawdown → size × dd_soft_scale; >dd_hard → flat (size 0 and
    # close open positions). Full size only resumes once equity reclaims its
    # prior high-water mark (hysteresis — not on a partial bounce).
    dd_scale_enable: bool = False
    dd_soft: float = 0.10  # 10% drawdown → reduce
    dd_soft_scale: float = 0.50  # …to half size
    dd_hard: float = 0.15  # 15% drawdown → go flat
    # 3. Volatility-regime sizing. Realized vol over vol_regime_window bars is
    # ranked against its own vol_regime_hist history; top quartile → shrink,
    # bottom quartile → grow (capped).
    vol_regime_enable: bool = False
    vol_regime_window: int = 20  # realized-vol lookback (bars)
    vol_regime_hist: int = 252  # percentile history (bars)
    vol_regime_hi_pct: float = 0.75  # ≥ this percentile → high-vol regime
    vol_regime_lo_pct: float = 0.25  # ≤ this percentile → low-vol regime
    vol_regime_hi_scale: float = 0.50  # halve size in high-vol regime
    vol_regime_lo_scale: float = 1.50  # 1.5× size in low-vol regime
    vol_regime_cap: float = 2.00  # never exceed 2× from this overlay
    # 4. Correlation-aware combined sizing. When correlated symbols (CORR_GROUP)
    # signal at the same time, the combined position is reduced because doubling
    # up on correlated names does not double diversification.
    corr_combined_enable: bool = False
    corr_combined_scale: float = 0.50  # per additional correlated open position


# Symbols treated as a single correlation cluster (all highly correlated to BTC)
CORR_GROUP: frozenset = frozenset(
    {
        "BTC/USDT:USDT",
        "ETH/USDT:USDT",
        "SOL/USDT:USDT",
        "BTC/USDT",
        "ETH/USDT",
        "SOL/USDT",
    }
)

RISK = RiskParams()

# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------
POLL_INTERVAL_SEC = 60  # seconds between candle checks (live mode)
ORDER_TYPE = "limit"  # "market" or "limit"
ENTRY_ORDER_TTL_SEC = 300  # cancel unfilled GTC entries after 5 minutes
# Post-only (maker) entry execution. When enabled the live trader posts passive
# limit orders that only ever fill as maker, retrying each bar and falling back
# to a market (taker) order after POST_ONLY_FALLBACK_BARS unfilled attempts. Off
# by default — opt in once you've validated fill rates on your venue.
POST_ONLY = os.getenv("POST_ONLY", "false").lower() == "true"
POST_ONLY_FALLBACK_BARS = int(os.getenv("POST_ONLY_FALLBACK_BARS", "2"))
SLIPPAGE_BPS = 5  # assumed slippage in basis points for backtest
# Trading fees (Bybit USDT-perp linear contracts, standard non-VIP tier).
# Taker = 0.055%, maker = 0.02%. Backtest exits (SL/TP/signal/eod) execute at
# market → taker; entries also assumed taker for a conservative cost estimate.
TAKER_FEE_BPS = 5.5  # 0.055 % per fill
MAKER_FEE_BPS = 2.0  # 0.02 % per fill (limit maker orders)
# Funding: Bybit charges/credits funding every 8h (00:00/08:00/16:00 UTC) on
# the position notional. Modeled conservatively as a holding cost (drag) since
# a trend-following strategy tends to sit on the crowded side that pays.
FUNDING_BPS = 1.0  # per-interval funding rate in bps (~0.01% per 8h)
FUNDING_HOURS = (0, 8, 16)  # UTC hours at which funding settles

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DATA_DIR = ROOT / "data" / "cache"
RESULTS_DIR = ROOT / "results"
LOG_DIR = ROOT / "logs"

for d in [DATA_DIR, RESULTS_DIR, LOG_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Alerting & notifications (live/alerter.py)
# ---------------------------------------------------------------------------
# Generic webhook (POST JSON). Compatible with Slack incoming webhooks,
# Discord webhooks, and ntfy.sh — the payload carries both `text` and
# `content` so the same URL works for either. Leave blank to disable.
ALERT_WEBHOOK_URL = os.getenv("ALERT_WEBHOOK_URL", "")
# ntfy.sh push notifications (free, no signup for basic use). Set NTFY_TOPIC
# to your chosen topic name and subscribe the ntfy app to it.
NTFY_TOPIC = os.getenv("NTFY_TOPIC", "")
NTFY_SERVER = os.getenv("NTFY_SERVER", "https://ntfy.sh")
# If neither a webhook nor ntfy is configured, alerts append here instead.
ALERT_LOG_FILE = Path(os.getenv("ALERT_LOG_FILE", str(ROOT / "alerts.log")))
# SQLite store for the last 100 alerts (exposed at GET /api/alerts).
ALERT_DB_FILE = Path(os.getenv("ALERT_DB_FILE", str(ROOT / "data" / "alerts.db")))
# Throttle window: the same alert (by dedup key) is sent at most once per this
# many seconds (default 1 hour) so a flapping condition can't spam the channel.
ALERT_THROTTLE_SEC = float(os.getenv("ALERT_THROTTLE_SEC", "3600"))

# ---------------------------------------------------------------------------
# Live metrics & realised-funding tracking (live/metrics.py)
# ---------------------------------------------------------------------------
# SQLite time-series of equity / PnL / realised funding, written each heartbeat
# tick and exposed at GET /api/metrics/live and GET /metrics (Prometheus).
METRICS_DB_FILE = Path(os.getenv("METRICS_DB_FILE", str(ROOT / "data" / "metrics.db")))
# Funding break-even (RUNBOOK §8): a trend follower tends to sit on the crowded
# side that *pays* funding, so realised funding is a holding cost. The strategy
# was validated against a conservative ~0.7 bp / 8h drag — while cumulative
# realised funding stays at/below that accrual (per 8h, on the open notional)
# the book is "break-even on funding"; above it the modeled edge erodes.
FUNDING_BREAKEVEN_BPS = float(os.getenv("FUNDING_BREAKEVEN_BPS", "0.7"))
# Fire a funding alert once cumulative realised funding exceeds the cumulative
# break-even accrual by more than this fraction (0.20 = 20% over break-even).
FUNDING_ALERT_OVERSHOOT = float(os.getenv("FUNDING_ALERT_OVERSHOOT", "0.20"))

# ---------------------------------------------------------------------------
# Web dashboard (app.py)
# ---------------------------------------------------------------------------
DASHBOARD_HOST = os.getenv("DASHBOARD_HOST", "127.0.0.1")
DASHBOARD_PORT = int(os.getenv("DASHBOARD_PORT", "8080"))

# ---------------------------------------------------------------------------
# TSMOM live execution / deploy-gate defaults (run_tsmom_live.py)
# ---------------------------------------------------------------------------
# Stationary-bootstrap resamples for the deploy-gate significance test.
TSMOM_GATE_N_BOOT = int(os.getenv("TSMOM_GATE_N_BOOT", "1000"))
# Refuse to trade on OHLCV older than this (hours) — guards against a stalled feed.
TSMOM_MAX_DATA_AGE_HOURS = float(os.getenv("TSMOM_MAX_DATA_AGE_HOURS", "2.0"))

# ---------------------------------------------------------------------------
# Configuration profiles & validation
# ---------------------------------------------------------------------------
# A profile is a named bundle of overrides (see config/profiles/). Selecting one
# mutates the singletons above in place. Auto-applied from TRADER_PROFILE at the
# bottom of this module; also callable explicitly via apply_profile().


def apply_profile(name: str | None) -> "object | None":
    """
    Apply a named configuration profile by mutating the live config singletons
    (STRATEGY, RISK, TSMOM_DEPLOY_PARAMS) and module globals in place.

    A falsy/"default" name is a no-op (returns None) so callers can pass an
    optional ``--profile`` straight through. Unknown names raise ``ValueError``.
    Returns the resolved ``config.profiles.Profile`` on success.
    """
    if not name or name.strip().lower() in ("", "default", "none"):
        return None

    from config.profiles import get_profile

    profile = get_profile(name)

    def _set_fields(obj: object, overrides: dict, label: str) -> None:
        for key, value in overrides.items():
            if not hasattr(obj, key):
                raise ValueError(f"Profile {profile.name!r}: unknown {label} field {key!r}")
            setattr(obj, key, value)

    _set_fields(STRATEGY, profile.strategy, "StrategyParams")
    _set_fields(RISK, profile.risk, "RiskParams")

    for key, value in profile.tsmom.items():
        if key not in TSMOM_DEPLOY_PARAMS:
            raise ValueError(f"Profile {profile.name!r}: unknown TSMOM key {key!r}")
        TSMOM_DEPLOY_PARAMS[key] = value

    g = globals()
    for key, value in profile.execution.items():
        if key not in g:
            raise ValueError(f"Profile {profile.name!r}: unknown settings global {key!r}")
        g[key] = value

    return profile


def validate_config(raise_on_error: bool = True) -> list[str]:
    """
    Validate the live module-level configuration (StrategyParams, RiskParams,
    the TSMOM deploy params, and the universe/execution globals). Returns a list
    of ``ERROR:`` / ``WARNING:`` strings.

    Zero-argument entry point — run early to catch misconfiguration before any
    order hits the exchange::

        python -c "from config.settings import validate_config; validate_config()"

    With ``raise_on_error`` (the default) a ``ConfigError`` is raised if any
    ERROR-level issue is found, after collecting the full list.
    """
    from config.validate import validate_config as _validate_params, ConfigError

    issues: list[str] = list(_validate_params(STRATEGY, RISK, raise_on_error=False))

    # ── TSMOM deploy params ────────────────────────────────────────────
    t = TSMOM_DEPLOY_PARAMS
    if t.get("lookback", 0) <= 0:
        issues.append(f"ERROR: TSMOM lookback ({t.get('lookback')}) must be > 0")
    if t.get("vol_window", 0) <= 0:
        issues.append(f"ERROR: TSMOM vol_window ({t.get('vol_window')}) must be > 0")
    tv = t.get("target_vol", 0)
    if not (0 < tv < 2):
        issues.append(f"ERROR: TSMOM target_vol ({tv}) must be in (0, 2)")
    ml = t.get("max_leverage", 0)
    if not (0 < ml <= 10):
        issues.append(f"ERROR: TSMOM max_leverage ({ml}) must be in (0, 10]")
    if t.get("rebalance", 0) < 1:
        issues.append(f"ERROR: TSMOM rebalance ({t.get('rebalance')}) must be >= 1")

    # ── Universe / execution globals ───────────────────────────────────
    if not SYMBOLS:
        issues.append("ERROR: SYMBOLS is empty — nothing to trade")
    if LOOKBACK_DAYS <= 0:
        issues.append(f"ERROR: LOOKBACK_DAYS ({LOOKBACK_DAYS}) must be > 0")
    for fee_name, fee_val in (
        ("TAKER_FEE_BPS", TAKER_FEE_BPS),
        ("MAKER_FEE_BPS", MAKER_FEE_BPS),
        ("SLIPPAGE_BPS", SLIPPAGE_BPS),
        ("FUNDING_BPS", FUNDING_BPS),
    ):
        if fee_val < 0:
            issues.append(f"ERROR: {fee_name} ({fee_val}) must be >= 0")
    if ORDER_TYPE not in ("market", "limit"):
        issues.append(f"ERROR: ORDER_TYPE ({ORDER_TYPE!r}) must be 'market' or 'limit'")
    if POLL_INTERVAL_SEC <= 0:
        issues.append(f"ERROR: POLL_INTERVAL_SEC ({POLL_INTERVAL_SEC}) must be > 0")
    if ENTRY_ORDER_TTL_SEC <= 0:
        issues.append(f"ERROR: ENTRY_ORDER_TTL_SEC ({ENTRY_ORDER_TTL_SEC}) must be > 0")
    if not (0 < DASHBOARD_PORT < 65536):
        issues.append(f"ERROR: DASHBOARD_PORT ({DASHBOARD_PORT}) must be in (0, 65536)")
    if TSMOM_GATE_N_BOOT < 1:
        issues.append(f"ERROR: TSMOM_GATE_N_BOOT ({TSMOM_GATE_N_BOOT}) must be >= 1")
    if TSMOM_MAX_DATA_AGE_HOURS <= 0:
        issues.append(f"ERROR: TSMOM_MAX_DATA_AGE_HOURS ({TSMOM_MAX_DATA_AGE_HOURS}) must be > 0")

    if raise_on_error:
        for issue in issues:
            if issue.startswith("ERROR"):
                raise ConfigError(issue[len("ERROR: ") :])
    return issues


# Auto-apply a profile selected via the environment. Default (unset) leaves the
# baseline config untouched, so existing behaviour is unchanged.
_ENV_PROFILE = os.getenv("TRADER_PROFILE", "").strip()
if _ENV_PROFILE:
    apply_profile(_ENV_PROFILE)
