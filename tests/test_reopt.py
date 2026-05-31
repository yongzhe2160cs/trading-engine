"""
Tests for the walk-forward re-optimisation engine (analysis.reopt) and the
config-rewrite plumbing it relies on.

These cover the parts that must be correct for the monthly run to be safe:
window splitting (no IS/OOS leakage), the grid optimiser picking the best IS
config, the >20% drift alert, history round-tripping, and — most importantly —
the in-place rewrite of config/settings.py being byte-faithful everywhere except
the params block (so an automated commit can never corrupt the file).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from analysis import reopt


# ── data factory ──────────────────────────────────────────────────────────────
def _series(n, trend, vol, seed, end="2026-05-01"):
    rng = np.random.default_rng(seed)
    log_ret = trend + vol * rng.standard_normal(n)
    close = 100.0 * np.exp(np.cumsum(log_ret))
    idx = pd.date_range(end=end, periods=n, freq="1h", tz="UTC")
    return pd.DataFrame(
        {
            "open": close,
            "high": close * 1.001,
            "low": close * 0.999,
            "close": close,
            "volume": np.ones(n),
        },
        index=idx,
    )


@pytest.fixture
def book():
    # ~2 years of hourly bars per leg, mild uptrend so TSMOM has something to size.
    n = 24 * 365 * 2
    return {
        "BTC_USDT_USDT": _series(n, 0.00010, 0.010, 1),
        "ETH_USDT_USDT": _series(n, 0.00012, 0.012, 2),
        "SOL_USDT_USDT": _series(n, 0.00015, 0.018, 3),
    }


# ── window splitting ────────────────────────────────────────────────────────
def test_windows_non_overlapping_and_sized():
    last = pd.Timestamp("2026-05-01", tz="UTC")
    w = reopt.walk_forward_windows(last, is_months=18, oos_months=6)
    # OOS sits at the end; IS immediately precedes it; they meet but don't overlap.
    assert w["oos_end"] == last
    # IS ends exactly where OOS starts — they meet but never overlap.
    assert w["is_end"] == w["oos_start"]
    assert w["is_start"] < w["is_end"] == w["oos_start"] < w["oos_end"]
    # ~6 months OOS, ~18 months IS (within a day of the month approximation).
    oos_days = (w["oos_end"] - w["oos_start"]).days
    is_days = (w["is_end"] - w["is_start"]).days
    assert abs(oos_days - 6 * 30.44) < 2
    assert abs(is_days - 18 * 30.44) < 2


def test_slice_book_half_open(book):
    last = reopt.book_last_timestamp(book)
    w = reopt.walk_forward_windows(last)
    is_book = reopt.slice_book(book, w["is_start"], w["is_end"])
    oos_book = reopt.slice_book(book, w["oos_start"], w["oos_end"])
    # No timestamp appears in both windows.
    for sym in book:
        overlap = is_book[sym].index.intersection(oos_book[sym].index)
        assert len(overlap) == 0
        # The boundary bar (is_end == oos_start) belongs to OOS, not IS.
        assert w["is_end"] not in is_book[sym].index


# ── drift / alert ─────────────────────────────────────────────────────────────
def test_param_drift_flags_above_threshold():
    old = {"lookback": 720, "target_vol": 0.20}
    new = {"lookback": 1008, "target_vol": 0.20}  # +40% lookback
    d = reopt.param_drift(old, new, threshold=0.20)
    assert d["flagged"] is True
    assert d["changes"]["lookback"]["pct_change"] == pytest.approx(0.4)
    assert d["changes"]["target_vol"]["pct_change"] == 0.0


def test_param_drift_within_band_not_flagged():
    old = {"lookback": 720, "target_vol": 0.20}
    new = {"lookback": 800, "target_vol": 0.22}  # +11%, +10%
    d = reopt.param_drift(old, new, threshold=0.20)
    assert d["flagged"] is False
    assert d["max_change"] < 0.20


def test_param_drift_zero_old_is_full_scale():
    d = reopt.param_drift({"x": 0.0}, {"x": 1.0})
    assert d["changes"]["x"]["pct_change"] == float("inf")
    assert d["flagged"] is True


# ── optimiser ─────────────────────────────────────────────────────────────────
def test_grid_iter_deterministic_and_complete():
    grid = {"lookback": [168, 336], "target_vol": [0.15, 0.20]}
    combos = list(reopt.grid_iter(grid))
    assert combos == [
        {"lookback": 168, "target_vol": 0.15},
        {"lookback": 168, "target_vol": 0.20},
        {"lookback": 336, "target_vol": 0.15},
        {"lookback": 336, "target_vol": 0.20},
    ]


def test_optimize_is_picks_best_and_is_deterministic(book):
    base = {
        "lookback": 720,
        "vol_window": 336,
        "target_vol": 0.20,
        "max_leverage": 1.0,
        "rebalance": 24,
    }
    last = reopt.book_last_timestamp(book)
    w = reopt.walk_forward_windows(last)
    is_book = reopt.slice_book(book, w["is_start"], w["is_end"])
    grid = {"lookback": [336, 720], "target_vol": [0.15, 0.20]}

    r1 = reopt.optimize_is(is_book, base, grid=grid, funding_bps=1.0)
    r2 = reopt.optimize_is(is_book, base, grid=grid, funding_bps=1.0)
    # Deterministic across runs.
    assert r1.best_params == r2.best_params
    assert r1.best_sharpe == r2.best_sharpe
    # The winner really is the leaderboard max, and structural params survive.
    assert r1.best_sharpe == max(s for _, s in r1.leaderboard)
    assert r1.best_params["vol_window"] == 336
    assert r1.best_params["max_leverage"] == 1.0
    assert r1.best_params["lookback"] in (336, 720)


def test_score_book_handles_empty():
    assert reopt.score_book(
        {},
        {
            "lookback": 720,
            "vol_window": 336,
            "target_vol": 0.20,
            "max_leverage": 1.0,
            "rebalance": 24,
        },
        5.5,
        5.0,
        1.0,
    ) == float("-inf")


# ── history ───────────────────────────────────────────────────────────────────
def test_history_round_trip(tmp_path):
    path = tmp_path / "reopt_history.csv"
    row = {
        "run_date": "2026-05",
        "lookback": 720,
        "target_vol": 0.20,
        "is_sharpe": 1.1,
        "oos_sharpe": 0.7,
        "gate_passed": True,
        "flagged": False,
        "applied": True,
        "note": "ok",
    }
    reopt.append_history(path, row)
    reopt.append_history(path, {**row, "run_date": "2026-06"})
    rows = reopt.load_history(path)
    assert len(rows) == 2
    assert rows[0]["run_date"] == "2026-05"
    assert rows[1]["run_date"] == "2026-06"
    # Header written once; all canonical columns present.
    assert set(reopt.HISTORY_COLUMNS).issubset(rows[0].keys())


def test_load_history_absent(tmp_path):
    assert reopt.load_history(tmp_path / "nope.csv") == []


# ── config rewrite ────────────────────────────────────────────────────────────
SETTINGS_FIXTURE = '''\
"""Module docstring."""
FOO = 1

# >>> TSMOM_REOPT_PARAMS_START
TSMOM_DEPLOY_PARAMS = {
    "lookback": 720,
    "vol_window": 336,
    "target_vol": 0.2,
    "max_leverage": 1.0,
    "rebalance": 24,
}
# <<< TSMOM_REOPT_PARAMS_END

BAR = 2
'''


def test_read_deploy_params(tmp_path):
    p = tmp_path / "settings.py"
    p.write_text(SETTINGS_FIXTURE)
    params = reopt.read_deploy_params(p)
    assert params == {
        "lookback": 720,
        "vol_window": 336,
        "target_vol": 0.20,
        "max_leverage": 1.0,
        "rebalance": 24,
    }


def test_write_deploy_params_round_trip_and_preserves_rest(tmp_path):
    p = tmp_path / "settings.py"
    p.write_text(SETTINGS_FIXTURE)
    new = {
        "lookback": 504,
        "vol_window": 336,
        "target_vol": 0.25,
        "max_leverage": 1.0,
        "rebalance": 24,
    }
    old = reopt.write_deploy_params(p, new)
    assert old["lookback"] == 720
    # Re-reading yields exactly the new params.
    assert reopt.read_deploy_params(p) == new
    text = p.read_text()
    # Everything outside the block is untouched.
    assert text.startswith('"""Module docstring."""\nFOO = 1\n')
    assert text.endswith("BAR = 2\n")
    # Markers survive for the next run.
    assert reopt.PARAMS_START in text
    assert reopt.PARAMS_END in text


def test_write_deploy_params_is_idempotent(tmp_path):
    p = tmp_path / "settings.py"
    p.write_text(SETTINGS_FIXTURE)
    same = reopt.read_deploy_params(p)
    before = p.read_text()
    reopt.write_deploy_params(p, same)
    # Writing back the identical params reproduces the file byte-for-byte.
    assert p.read_text() == before


def test_missing_markers_raise(tmp_path):
    p = tmp_path / "settings.py"
    p.write_text("FOO = 1\nTSMOM_DEPLOY_PARAMS = {}\n")
    with pytest.raises(ValueError):
        reopt.read_deploy_params(p)
    with pytest.raises(ValueError):
        reopt.write_deploy_params(p, {"lookback": 1})


def test_real_settings_file_is_parseable():
    """The shipped config/settings.py must expose a readable params block so the
    live re-optimiser can round-trip it."""
    import config.settings as settings

    params = reopt.read_deploy_params(Path(settings.__file__))
    assert params == settings.TSMOM_DEPLOY_PARAMS
    assert set(params.keys()) == set(reopt.PARAM_KEYS)
