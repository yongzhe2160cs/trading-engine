#!/usr/bin/env python3
"""
Walk-forward re-optimisation engine for the TSMOM book.

Markets evolve; a config tuned once and frozen drifts out of regime. This module
is the testable core behind ``run_monthly_reopt.py``: it splits the recent
history into an in-sample (IS) tuning window and a held-out out-of-sample (OOS)
validation window, grid-searches the deployable TSMOM parameters on IS, scores
the winner on OOS, and provides the plumbing to (a) detect when the new config
drifts far enough from the live one to need a human, (b) append a row to the
parameter-stability history, and (c) rewrite the params block in
``config/settings.py`` in place.

Nothing here touches the network or the filesystem unless you call the explicit
history/config writers — the optimisation functions are pure given the data, so
they are cheap to unit-test. The orchestration (download → optimise → validate →
gate → commit) lives in ``run_monthly_reopt.py``.

Design choices that keep this honest:
  * IS and OOS never overlap — OOS is the most recent `oos_months`, IS is the
    `is_months` immediately before it. The winner is picked ONLY on IS; OOS is
    looked at once, as validation.
  * The selection metric is the equal-capital 3-major portfolio Sharpe net of
    fees + funding (the same book the deploy gate judges), not a single asset.
  * Only the parameters a desk would actually re-tune are swept (lookback, vol
    target); structural choices (vol window, leverage cap, daily rebalance) stay
    fixed at the live values unless the caller overrides the grid.
"""

from __future__ import annotations

import ast
import csv
import itertools
import math
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from strategy.tsmom import TsmomParams, backtest_tsmom_portfolio

# Sentinel markers delimiting the rewritable params block in config/settings.py.
PARAMS_START = "# >>> TSMOM_REOPT_PARAMS_START"
PARAMS_END = "# <<< TSMOM_REOPT_PARAMS_END"
PARAMS_NAME = "TSMOM_DEPLOY_PARAMS"
# Canonical key order written back to settings (matches the literal there).
PARAM_KEYS = ("lookback", "vol_window", "target_vol", "max_leverage", "rebalance")

# Days per month used to translate the "18 months / 6 months" spec into a
# timestamp cut on hourly data (Gregorian average month length).
DAYS_PER_MONTH = 30.44

# Only sweep what a desk would actually re-tune. Structural params (vol_window,
# max_leverage, rebalance) are held at the live values via the `base` config.
DEFAULT_GRID: dict[str, list] = {
    "lookback": [168, 336, 504, 720, 1008],
    "target_vol": [0.15, 0.20, 0.25],
}

# Columns of reopt_history.csv, in order. One row per monthly run.
HISTORY_COLUMNS = [
    "run_date",
    "is_start",
    "is_end",
    "oos_start",
    "oos_end",
    "lookback",
    "vol_window",
    "target_vol",
    "max_leverage",
    "rebalance",
    "is_sharpe",
    "oos_sharpe",
    "gate_passed",
    "flagged",
    "applied",
    "note",
]


# ── window splitting ────────────────────────────────────────────────────────
def book_last_timestamp(data: dict) -> pd.Timestamp:
    """The most recent bar common to the whole book — the min over each leg's
    last timestamp, so every leg has data through the OOS window end."""
    if not data:
        raise ValueError("no data")
    return min(df.index[-1] for df in data.values())


def walk_forward_windows(
    last_ts: pd.Timestamp,
    is_months: int = 18,
    oos_months: int = 6,
    embargo_days: float = 0.0,
) -> dict:
    """Carve the (non-overlapping) IS and OOS windows ending at ``last_ts``.

    OOS is the most recent ``oos_months``. IS is the ``is_months`` ending one
    ``embargo_days`` **gap** before OOS starts — a López de Prado purge+embargo.

    With ``embargo_days=0`` (the default) IS abuts OOS exactly, reproducing the
    original contiguous split bit-for-bit. With a positive embargo a gap of that
    width sits between the windows and belongs to *neither*: it is dropped from
    both the IS tuning slice and the OOS scoring slice. That gap removes the two
    boundary leaks a contiguous split carries:

      * **purge** — the last IS positions are held into (and their forward-return
        labels overlap) the start of OOS, so an IS bar's outcome partly depends
        on OOS bars; the gap drops those bars from IS.
      * **embargo** — the realised return / vol-target series is serially
        correlated, so OOS bars right after the boundary share regime information
        with the IS tail and flatter the OOS score; the gap drops those too.

    Returns the four window boundaries plus ``embargo_start``/``embargo_end``
    (== ``is_end``/``oos_start``) delimiting the dropped gap. Slicing stays
    half-open on the right so no bar lands in two windows."""
    oos_end = pd.Timestamp(last_ts)
    oos_start = oos_end - pd.Timedelta(days=oos_months * DAYS_PER_MONTH)
    is_end = oos_start - pd.Timedelta(days=max(embargo_days, 0.0))
    is_start = is_end - pd.Timedelta(days=is_months * DAYS_PER_MONTH)
    return {
        "is_start": is_start,
        "is_end": is_end,
        "oos_start": oos_start,
        "oos_end": oos_end,
        "embargo_start": is_end,
        "embargo_end": oos_start,
        "embargo_days": float(max(embargo_days, 0.0)),
    }


def recommended_embargo_days(params: dict, bars_per_day: float = 24.0) -> float:
    """A defensible purge+embargo width (in days) for a TSMOM config.

    Combines the two horizons that leak across a contiguous IS/OOS boundary:
      * the **holding/label** horizon — a position decided on the last IS
        rebalance bar is held ``rebalance`` bars and its forward return reaches
        into OOS (the purge), and
      * the **vol-estimation** window — the vol-targeted return magnitude is
        autocorrelated over ``vol_window`` bars, so OOS scores near the boundary
        share regime information with IS (the embargo).

    Returns ``ceil((rebalance + vol_window) / bars_per_day)`` — e.g. the deploy
    config (rebalance=24, vol_window=336) → 15 days. Monotonically increasing in
    both ``rebalance`` and ``vol_window``. Falls back to the holding horizon
    alone when ``vol_window`` is absent."""
    rebalance = float(params.get("rebalance", 1) or 1)
    vol_window = float(params.get("vol_window", 0) or 0)
    bars = max(rebalance + vol_window, 1.0)
    return float(math.ceil(bars / max(bars_per_day, 1.0)))


def slice_book(data: dict, start: pd.Timestamp, end: pd.Timestamp) -> dict:
    """Half-open [start, end) slice of every leg. Drops legs left empty."""
    out = {}
    for sym, df in data.items():
        sl = df[(df.index >= start) & (df.index < end)]
        if len(sl):
            out[sym] = sl
    return out


# ── scoring & optimisation ──────────────────────────────────────────────────
@dataclass
class OptimizeResult:
    best_params: dict  # full TsmomParams kwargs of the winner
    best_sharpe: float  # IS portfolio Sharpe of the winner
    leaderboard: list = field(default_factory=list)  # [(params, sharpe), ...] desc


def _build_params(base: dict, overrides: dict) -> dict:
    """Merge swept overrides onto the fixed base, keeping only TsmomParams keys."""
    merged = {**base, **overrides}
    return {k: merged[k] for k in PARAM_KEYS if k in merged}


def score_book(
    data: dict, params: dict, fee_bps: float, slippage_bps: float, funding_bps: float
) -> float:
    """Equal-capital 3-major portfolio Sharpe (net of costs) for one config.
    Returns -inf if the book can't be formed (no overlapping bars / too short)."""
    m = backtest_tsmom_portfolio(
        data,
        TsmomParams(**params),
        fee_bps=fee_bps,
        slippage_bps=slippage_bps,
        funding_bps=funding_bps,
    )
    if "error" in m or m.get("total_bars", 0) < 2:
        return float("-inf")
    return float(m["sharpe"])


def grid_iter(grid: dict):
    """Yield each override dict from the cartesian product of a {param: [values]}
    grid, in a deterministic order."""
    keys = list(grid.keys())
    for combo in itertools.product(*(grid[k] for k in keys)):
        yield dict(zip(keys, combo))


def optimize_is(
    data: dict,
    base: dict,
    grid: dict | None = None,
    fee_bps: float = 5.5,
    slippage_bps: float = 5.0,
    funding_bps: float = 1.0,
) -> OptimizeResult:
    """Grid-search the swept params on the IS book; pick the highest-Sharpe
    config. ``base`` supplies the fixed structural params; ``grid`` (defaults to
    DEFAULT_GRID) supplies the swept values. Deterministic: ties break toward the
    combo seen first in grid order."""
    grid = grid or DEFAULT_GRID
    board = []
    for ov in grid_iter(grid):
        params = _build_params(base, ov)
        board.append((params, score_book(data, params, fee_bps, slippage_bps, funding_bps)))
    board.sort(key=lambda x: x[1], reverse=True)
    if not board or board[0][1] == float("-inf"):
        raise ValueError("no viable parameter set on the in-sample window")
    return OptimizeResult(best_params=board[0][0], best_sharpe=board[0][1], leaderboard=board)


# ── stability / alert ─────────────────────────────────────────────────────────
def param_drift(old: dict, new: dict, threshold: float = 0.20) -> dict:
    """Relative change of each swept param old → new. ``flagged`` is True if any
    param moved by more than ``threshold`` (fractional, so 0.20 = 20%), which is
    the cue for human review before auto-applying. Params present in ``new`` but
    not ``old`` (or with a zero old value) are treated as a full-scale change."""
    changes = {}
    max_change = 0.0
    for k in new:
        if k not in old:
            continue
        o, n = float(old[k]), float(new[k])
        pct = abs(n - o) / abs(o) if o != 0 else (0.0 if n == 0 else float("inf"))
        changes[k] = {"old": old[k], "new": new[k], "pct_change": pct}
        max_change = max(max_change, pct)
    return {
        "changes": changes,
        "max_change": max_change,
        "flagged": max_change > threshold,
        "threshold": threshold,
    }


# ── parameter-stability history ───────────────────────────────────────────────
def append_history(path: str | Path, row: dict) -> None:
    """Append one monthly result to reopt_history.csv, writing the header if the
    file is new. Unknown keys are ignored; missing keys are blank."""
    path = Path(path)
    new_file = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=HISTORY_COLUMNS, extrasaction="ignore")
        if new_file:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in HISTORY_COLUMNS})


def load_history(path: str | Path) -> list[dict]:
    """Read reopt_history.csv into a list of row dicts (empty list if absent)."""
    path = Path(path)
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


# ── config rewrite ────────────────────────────────────────────────────────────
def render_params_block(params: dict) -> str:
    """Render the canonical TSMOM_DEPLOY_PARAMS literal (without sentinels).
    Double-quoted keys match the hand-written style in config/settings.py, so a
    no-op rewrite is byte-stable rather than churning the quote style."""
    lines = [f"{PARAMS_NAME} = {{"]
    for k in PARAM_KEYS:
        if k in params:
            lines.append(f'    "{k}": {params[k]!r},')
    lines.append("}")
    return "\n".join(lines)


def _marker_span(lines: list[str]) -> tuple[int, int]:
    """Indices of the START and END marker lines. Raises if either is missing."""
    start = end = None
    for i, ln in enumerate(lines):
        if ln.strip() == PARAMS_START:
            start = i
        elif ln.strip() == PARAMS_END:
            end = i
    if start is None or end is None or end <= start:
        raise ValueError("TSMOM_REOPT_PARAMS sentinel markers not found / malformed")
    return start, end


def read_deploy_params(settings_path: str | Path) -> dict:
    """Parse the current TSMOM_DEPLOY_PARAMS dict straight from the settings file
    (without importing it), so it can be diffed against a freshly tuned config."""
    lines = Path(settings_path).read_text().splitlines()
    start, end = _marker_span(lines)
    block = "\n".join(lines[start + 1 : end])
    expr = block.split("=", 1)[1].strip()
    return ast.literal_eval(expr)


def write_deploy_params(settings_path: str | Path, params: dict) -> dict:
    """Replace the literal between the sentinel markers with ``params`` rendered
    canonically. Returns the previous params dict. Leaves everything else in the
    file byte-for-byte unchanged."""
    path = Path(settings_path)
    text = path.read_text()
    trailing_nl = text.endswith("\n")
    lines = text.splitlines()
    start, end = _marker_span(lines)
    old = read_deploy_params(settings_path)
    block = render_params_block(params).splitlines()
    new_lines = lines[: start + 1] + block + lines[end:]
    out = "\n".join(new_lines)
    if trailing_nl:
        out += "\n"
    path.write_text(out)
    return old
