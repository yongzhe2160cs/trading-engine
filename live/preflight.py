"""
Startup pre-flight checklist for live trading.

Run before the loop places a single order. Verifies, and FAILS LOUDLY on any
critical problem:

  1. API credentials are present
  2. The exchange is reachable and the keys authenticate (equity query succeeds)
  3. Account balance is above a configured minimum
  4. No stuck/unmanaged positions (exchange holds something local state doesn't)
  5. Risk limits are sanely configured (no ERROR-level config issues)

``run_preflight`` returns the list of ``CheckResult``; ``assert_preflight`` runs
them and raises ``PreflightError`` if any *critical* check failed, so an
entry-point can simply call it and let the process die with a clear message.
"""

from __future__ import annotations

from dataclasses import dataclass

from config.settings import (
    SYMBOLS,
    RISK,
    STRATEGY,
    API_KEY,
    API_SECRET,
)
from config.validate import validate_config
from live.reconcile import _exchange_side, _exchange_size, _query_position
from live.state import load_state
from utils.logger import get_logger
from utils.obs_log import log_event

log = get_logger("preflight")

# Component tag for the structured launch go/no-go events emitted by
# assert_preflight (see utils.obs_log + GET /api/logs?component=preflight).
_OBS = "preflight"

# Minimum tradeable balance (USDT). Below this, position sizing rounds to dust
# and fees dominate — refuse to start.
DEFAULT_MIN_BALANCE = 100.0


class PreflightError(RuntimeError):
    """Raised by assert_preflight when a critical check fails."""


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str = ""
    critical: bool = True

    def __str__(self) -> str:
        flag = "OK  " if self.passed else ("FAIL" if self.critical else "WARN")
        return f"[{flag}] {self.name}: {self.detail}"


def run_preflight(
    broker,
    symbols=SYMBOLS,
    risk=RISK,
    strategy=STRATEGY,
    min_balance: float = DEFAULT_MIN_BALANCE,
    require_credentials: bool = True,
) -> list:
    """
    Execute all pre-flight checks against ``broker`` and current config.
    ``broker`` is injectable (mock) for testing. Returns a list of CheckResult.
    """
    results: list = []

    # 1. Credentials present ------------------------------------------------
    if require_credentials:
        have_creds = bool(API_KEY) and bool(API_SECRET)
        results.append(
            CheckResult(
                "api_credentials",
                have_creds,
                (
                    "API key & secret present"
                    if have_creds
                    else "BYBIT_API_KEY / BYBIT_API_SECRET missing from environment"
                ),
            )
        )
    else:
        results.append(
            CheckResult(
                "api_credentials",
                True,
                "skipped (credentials not required in this mode)",
                critical=False,
            )
        )

    # 2 + 3. Connectivity + balance (one equity read) -----------------------
    equity = None
    try:
        equity = float(broker.get_equity())
    except Exception as e:
        results.append(CheckResult("api_connectivity", False, f"equity query raised: {e}"))
    else:
        connected = equity > 0
        results.append(
            CheckResult(
                "api_connectivity",
                connected,
                (
                    f"exchange reachable, equity={equity:.2f} USDT"
                    if connected
                    else "equity query returned 0 — keys invalid, wrong network, or empty account"
                ),
            )
        )

    if equity is not None:
        enough = equity >= min_balance
        results.append(
            CheckResult(
                "min_balance",
                enough,
                (
                    f"balance {equity:.2f} ≥ minimum {min_balance:.2f} USDT"
                    if enough
                    else f"balance {equity:.2f} < minimum {min_balance:.2f} USDT"
                ),
            )
        )

    # 4. No stuck / unmanaged positions ------------------------------------
    try:
        local = load_state()
    except Exception:
        local = {}
    orphans, managed = [], []
    query_failed = None
    for sym in symbols:
        # ``get_position`` returns ``None`` for BOTH a flat book and an API
        # error, so the bare call would read an unreadable exchange as "no
        # position" — a false green on this safety gate. ``_query_position``
        # surfaces the error as "unknown" so we fail the check and block start.
        try:
            status, live = _query_position(broker, sym)
        except Exception as e:
            query_failed = str(e)
            break
        if status == "unknown":
            query_failed = "exchange position state unreadable (API error)"
            break
        if live is None:
            continue
        desc = f"{sym} {_exchange_side(live)} {_exchange_size(live)}"
        (managed if sym in local else orphans).append(desc)

    if query_failed is not None:
        results.append(
            CheckResult("no_stuck_positions", False, f"could not query positions: {query_failed}")
        )
    elif orphans:
        results.append(
            CheckResult(
                "no_stuck_positions",
                False,
                "unmanaged exchange position(s) with no local state: "
                + "; ".join(orphans)
                + " — reconcile or close before starting",
            )
        )
    else:
        detail = "no open positions"
        if managed:
            detail = "open positions all tracked in local state: " + "; ".join(managed)
        results.append(CheckResult("no_stuck_positions", True, detail))

    # 5. Risk limits configured --------------------------------------------
    issues = validate_config(strategy, risk)
    errors = [i for i in issues if i.startswith("ERROR")]
    warnings = [i for i in issues if i.startswith("WARNING")]
    if errors:
        results.append(
            CheckResult(
                "risk_limits", False, f"{len(errors)} config error(s): " + " | ".join(errors)
            )
        )
    else:
        detail = "config valid"
        if warnings:
            detail += f" ({len(warnings)} warning(s) — review)"
        results.append(CheckResult("risk_limits", True, detail))
    # Belt-and-braces: core risk knobs must be present and sane.
    bad = []
    if not (0 < getattr(risk, "risk_per_trade", 0) <= 0.10):
        bad.append(f"risk_per_trade={risk.risk_per_trade}")
    if getattr(risk, "max_open_trades", 0) <= 0:
        bad.append(f"max_open_trades={risk.max_open_trades}")
    if getattr(risk, "max_total_dd", 0) <= 0:
        bad.append(f"max_total_dd={risk.max_total_dd}")
    if getattr(risk, "min_rrr", 0) < 1:
        bad.append(f"min_rrr={risk.min_rrr}")
    results.append(
        CheckResult(
            "risk_limits_sane",
            not bad,
            (
                "core risk limits present and sane"
                if not bad
                else "implausible risk limits: " + ", ".join(bad)
            ),
        )
    )

    return results


def assert_preflight(broker, **kwargs) -> list:
    """
    Run pre-flight and raise PreflightError if any critical check fails.
    Logs every check; on failure logs the failing ones in red and raises.
    """
    results = run_preflight(broker, **kwargs)
    failed = [r for r in results if not r.passed and r.critical]

    log.info("[bold]── Pre-flight checklist ──[/bold]")
    for r in results:
        if r.passed:
            log.info(f"[green]{r}[/green]")
            level = "info"
        elif r.critical:
            log.error(f"[red]{r}[/red]")
            level = "error"
        else:
            log.warning(f"[yellow]{r}[/yellow]")
            level = "warning"
        # One event per check: preflight runs once at startup, so the full
        # checklist (≈6 checks) is a bounded, complete go/no-go audit record.
        log_event(
            _OBS,
            "preflight_check",
            level=level,
            name=r.name,
            passed=r.passed,
            critical=r.critical,
            detail=r.detail,
        )

    if failed:
        names = ", ".join(r.name for r in failed)
        log_event(
            _OBS,
            "preflight_failed",
            level="critical",
            n_failed=len(failed),
            failed=[r.name for r in failed],
        )
        raise PreflightError(
            f"Pre-flight FAILED ({len(failed)} critical check(s): {names}) — "
            f"refusing to start. Fix the above and retry."
        )
    log.info("[green]Pre-flight passed — clear to start.[/green]")
    log_event(_OBS, "preflight_passed", n_checks=len(results))
    return results
