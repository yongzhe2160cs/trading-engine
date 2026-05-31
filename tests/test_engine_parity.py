"""
Dual-engine parity / divergence guard.
=======================================

The repo contains **two** backtest engines that share an EMA / RSI / ATR
strategy *family* but are otherwise independent codebases:

* ``core/``            — ``core.backtester.Backtester`` running
                         ``core.strategy.VATFMRStrategy`` (a self-contained
                         **spot**, single-take-profit demo engine).
* ``backtest/`` +      — ``backtest.engine.run_backtest`` driven by
  ``strategy/`` +        ``strategy.signals`` / ``strategy.indicators`` and
  ``risk/``              ``risk.manager`` (the **validated perps** engine with
                         funding, partial TP1/TP2, liquidation, gap risk and
                         the dynamic-risk overlays).

**The validated engine is authoritative.** The web dashboard (``app.py``)
sources every backtest number it displays from ``backtest.engine.run_backtest``;
the only thing it imports from ``core/`` is ``core.data_manager.DataManager``
(live price/candle fetch). ``core.backtester`` / ``core.strategy`` /
``core.optimizer`` / ``core.live_engine`` are a standalone legacy engine that is
**not wired into any dashboard route, run-script or the live trader** — they are
exercised only by their own unit tests. See ``ENGINE_PARITY.md``.

Why this suite exists
---------------------
The original worry was "the two engines can silently produce different results
with no test catching it". They *do* produce different results on the same
OHLCV — by design, because they implement different entry filters and a
different (spot vs. perps) cost model. A naive "returns match within 0.1%"
assertion is therefore **false** and is deliberately NOT made here (see
:class:`TestEndToEndDivergence`, which measures and bounds the divergence
instead).

What this suite *does* pin down — the layers where the engines must NOT diverge:

1. :class:`TestArchitectureContract` — the dashboard's backtest numbers come
   from ``backtest.engine``, never from ``core``. This is the real
   silent-divergence guard: it fails the moment someone re-wires the dashboard
   to the legacy engine.
2. :class:`TestMetricDefinitionParity` — both engines compute Sharpe and
   max-drawdown with the *identical* formula (daily returns annualised by
   √365; drawdown = max((peak − equity) / peak)). Fed the same equity curve
   they return the same numbers, so a metric can never silently mean two
   different things across engines.
3. :class:`TestIndicatorParity` — the shared EMA is bit-for-bit identical;
   RSI/ATR differ *intentionally* (Wilder-EWM in the validated engine vs.
   simple-rolling in core). The intentional difference is pinned so it cannot
   change unnoticed.
4. :class:`TestCashConservation` — both engines conserve cash: when flat at the
   end of a run, ``final_equity == initial + Σ net_pnl``. No silent cash leak.

Together these catch the divergence that actually matters (engine *mechanics*
and the dashboard's data source) while documenting the strategy-level
differences that are intentional.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from core.backtester import Backtester
from core.strategy import VATFMRStrategy
from backtest.engine import run_backtest, BacktestResult, Trade
from strategy.indicators import add_indicators as validated_add_indicators
from config.settings import StrategyParams

ROOT = Path(__file__).resolve().parent.parent

# Relative tolerance for "must be bit-for-bit identical" comparisons (EMA,
# cash conservation against the raw float curve).
EXACT_RTOL = 1e-9
# The validated engine returns metric strings rounded to 2 decimals, so
# cross-engine metric-definition comparisons are limited to that precision.
ROUND_ATOL = 0.01


# ── Shared fixtures ───────────────────────────────────────────────────────────


def _trending_ohlcv(n: int = 2500, seed: int = 11) -> pd.DataFrame:
    """Deterministic OHLCV with drift + cycles + noise.

    The cyclic component makes the fast/slow EMAs cross repeatedly so that
    *both* engines actually take trades — a flat random walk starves the
    validated engine (volume/trend/RSI filters) of entries.
    """
    idx = pd.date_range("2023-01-01", periods=n, freq="1h", tz="UTC")
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    logp = (
        np.log(20_000)
        + 0.0002 * t  # gentle drift
        + 0.06 * np.sin(2 * np.pi * t / 300)  # cycles → EMA crosses
        + np.cumsum(rng.normal(0, 0.004, n))  # noise
    )
    close = np.exp(logp)
    high = close * (1 + np.abs(rng.normal(0, 0.0025, n)))
    low = close * (1 - np.abs(rng.normal(0, 0.0025, n)))
    open_ = np.concatenate([[close[0]], close[:-1]])
    volume = rng.uniform(80, 260, n)
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=idx,
    )


def _validated_params() -> StrategyParams:
    """Validated-engine params configured for maximum overlap with core's
    VATFMR demo: the filters that core simply does not have (ADX, vol
    percentile, adaptive SL, min-edge) are switched off, the trend EMA is kept
    on the same timeframe, and partial TPs are disabled so both engines use a
    single take-profit. The cost model (spot vs. perps) still differs — that is
    an intentional, documented divergence, not something this config hides."""
    return StrategyParams(
        ema_fast=9,
        ema_slow=21,
        ema_trend=200,
        rsi_period=14,
        atr_period=14,
        atr_sl_mult=2.5,
        atr_tp_mult=2.5 * 2.5,
        adx_filter=False,
        vol_filter=False,
        atr_sl_adaptive=False,
        min_edge_filter=False,
        htf_resample="",  # same-TF trend EMA, like core
        long_only=True,
        trail_enable=True,
        cooldown_bars=0,
        partial_tp_enable=False,
    )


@pytest.fixture(scope="module")
def fixture_df() -> pd.DataFrame:
    return _trending_ohlcv()


def _run_core(df: pd.DataFrame) -> dict:
    """Run the legacy core engine; return a normalised metrics dict."""
    strat = VATFMRStrategy(
        ema_fast_period=9,
        ema_slow_period=21,
        ema_long_period=200,
        atr_period=14,
        atr_multiplier=2.5,
        enable_shorting=False,
    )
    bt = Backtester(
        initial_capital=10_000.0,
        fee_rate=0.001,
        slippage_rate=0.0005,
        risk_reward_ratio=2.5,
    )
    res = bt.run(df, strat)
    m = res["metrics"]
    return {
        "n_trades": int(m["total_trades"]),
        "total_return_pc": float(m["net_profit_pc"]),
        "sharpe": float(m["sharpe_ratio"]),
        "max_dd_pc": float(m["max_drawdown_pc"]),
        "final_equity": float(m["final_equity"]),
        "sum_net_pnl": float(sum(t["net_pnl"] for t in res["trades"])),
        "raw": res,
    }


def _run_validated(df: pd.DataFrame) -> dict:
    """Run the validated perps engine; return a normalised metrics dict."""
    res = run_backtest(
        df_raw=df,
        symbol="TEST",
        params=_validated_params(),
        initial_equity=10_000.0,
        slippage_bps=5,
        fee_bps=10,
        maker_bps=10,
        funding_bps=0,
    )
    m = res.metrics()
    return {
        "n_trades": int(m["n_trades"]),
        "total_return_pc": float(m["total_return"].replace("%", "")),
        "sharpe": float(m["sharpe_daily"]),
        "max_dd_pc": abs(float(m["max_drawdown"].replace("%", ""))),
        "final_equity": float(res.equity_curve.iloc[-1]),  # raw float, not 2dp string
        "sum_net_pnl": float(sum(t.net_pnl for t in res.trades)),
        "raw": res,
    }


def _canonical_max_dd_pc(curve: pd.Series) -> float:
    """The one true max-drawdown formula, in percent."""
    peak = curve.cummax()
    return float(((peak - curve) / peak).max() * 100)


# ── 1. Architecture contract: dashboard sources numbers from backtest/ ─────────


class TestArchitectureContract:
    """The single most important guard: the dashboard must source its backtest
    numbers from the validated engine, never from the legacy ``core`` engine.
    These tests scan source statically (no ``import app`` side effects)."""

    def _app_source(self) -> str:
        return (ROOT / "app.py").read_text()

    def test_dashboard_imports_validated_engine(self):
        src = self._app_source()
        assert (
            "from backtest.engine import run_backtest" in src
        ), "Dashboard must import run_backtest from the validated backtest.engine"

    def test_dashboard_does_not_use_core_backtester(self):
        """app.py may use core.data_manager (live data) but must NOT pull the
        legacy Backtester / VATFMRStrategy / optimizer / live_engine — those
        would put un-validated numbers on the dashboard."""
        src = self._app_source()
        forbidden = [
            "core.backtester",
            "core.strategy",
            "core.optimizer",
            "core.live_engine",
            "VATFMRStrategy",
        ]
        leaked = [tok for tok in forbidden if tok in src]
        assert not leaked, (
            f"app.py references the legacy core engine ({leaked}); the dashboard "
            f"must source backtest numbers from backtest.engine only."
        )

    def test_core_backtester_is_standalone(self):
        """Pin core's "not wired into the product" status: no run-script and no
        route imports the legacy backtester/optimizer/live_engine. If a future
        change wires it back in, this fails and forces a parity re-evaluation."""
        offenders: list[str] = []
        forbidden = re.compile(
            r"from core\.(backtester|optimizer|live_engine) import|"
            r"import core\.(backtester|optimizer|live_engine)"
        )
        for py in ROOT.glob("*.py"):
            # Skip the duplicate " 2.py"/" 3.py" parallel-fleet junk files.
            if re.search(r" \d+\.py$", py.name):
                continue
            if forbidden.search(py.read_text()):
                offenders.append(py.name)
        assert not offenders, (
            f"Legacy core engine is imported by run-scripts {offenders}; it is "
            f"meant to be standalone. Update ENGINE_PARITY.md if this is intended."
        )


# ── 2. Metric-definition parity: same curve → same Sharpe / max-DD ─────────────


class TestMetricDefinitionParity:
    """Feed the *identical* equity curve to each engine's metric routine and
    assert they return the same Sharpe and max-drawdown. This proves the two
    engines share one metric definition, so a number can never silently mean
    two different things across engines."""

    @staticmethod
    def _synthetic_curve() -> pd.Series:
        idx = pd.date_range("2024-01-01", periods=24 * 40, freq="1h", tz="UTC")
        rng = np.random.default_rng(3)
        eq = 10_000 * np.exp(np.cumsum(rng.normal(0.0001, 0.003, len(idx))))
        return pd.Series(eq, index=idx)

    def _core_metrics(self, curve: pd.Series) -> dict:
        bt = Backtester(initial_capital=10_000.0)
        bt.equity_history = [
            {"timestamp": t, "equity": float(v), "cash": float(v), "price": float(v)}
            for t, v in curve.items()
        ]
        bt.trades = []
        return bt.calculate_performance_metrics()["metrics"]

    def _validated_metrics(self, curve: pd.Series) -> dict:
        # metrics() needs ≥1 trade; a dummy trade does not affect the
        # curve-derived sharpe_daily / max_drawdown we compare here.
        dummy = Trade(
            symbol="X",
            side="long",
            entry_time=curve.index[0],
            entry_price=100.0,
            exit_time=curve.index[1],
            exit_price=101.0,
            size=1.0,
            sl=99.0,
            tp=102.0,
            exit_reason="tp",
            initial_sl=99.0,
            initial_tp=102.0,
            fee=0.0,
        )
        return BacktestResult(trades=[dummy], equity_curve=curve, params=None, symbol="X").metrics()

    def test_max_drawdown_definition_matches(self):
        curve = self._synthetic_curve()
        canonical = _canonical_max_dd_pc(curve)
        core_dd = self._core_metrics(curve)["max_drawdown_pc"]
        valid_dd = abs(float(self._validated_metrics(curve)["max_drawdown"].replace("%", "")))
        # core exposes the full float → must equal the canonical formula exactly
        assert core_dd == pytest.approx(canonical, rel=EXACT_RTOL)
        # validated exposes a 2dp string → must equal canonical to rounding
        assert valid_dd == pytest.approx(canonical, abs=ROUND_ATOL)

    def test_sharpe_definition_matches(self):
        """Both annualise daily returns by √365. Same curve → same Sharpe."""
        curve = self._synthetic_curve()
        core_sharpe = self._core_metrics(curve)["sharpe_ratio"]
        valid_sharpe = float(self._validated_metrics(curve)["sharpe_daily"])
        assert core_sharpe == pytest.approx(valid_sharpe, abs=ROUND_ATOL)


# ── 3. Indicator parity: EMA identical, RSI/ATR intentionally different ─────────


class TestIndicatorParity:
    """The shared EMA must be identical across engines; RSI and ATR differ by
    design (Wilder-EWM in the validated engine vs. simple-rolling-mean in core).
    The intentional difference is pinned so it can't drift silently."""

    @pytest.fixture(scope="class")
    def aligned(self, fixture_df=None):
        df = _trending_ohlcv()
        core_df = VATFMRStrategy(
            ema_fast_period=9, ema_slow_period=21, ema_long_period=200, atr_period=14
        ).calculate_indicators(df)
        valid_df = validated_add_indicators(df, _validated_params())
        common = core_df.index.intersection(valid_df.index)
        return core_df.loc[common], valid_df.loc[common]

    def test_ema_is_identical(self, aligned):
        core_df, valid_df = aligned
        for col in ("ema_fast", "ema_slow"):
            rel = ((core_df[col] - valid_df[col]).abs() / valid_df[col].abs()).max()
            assert rel < EXACT_RTOL, f"{col} diverged across engines (rel diff {rel:.2e})"

    def test_rsi_atr_differ_by_design(self, aligned):
        """Regression-pin the intentional method difference. Core uses a simple
        rolling mean for RSI/ATR; the validated engine uses Wilder EWM. If these
        are ever unified, this test fails — update ENGINE_PARITY.md and remove
        the pin rather than silently changing one engine's numbers."""
        core_df, valid_df = aligned
        rsi_diff = (core_df["rsi"] - valid_df["rsi"]).abs().max()
        atr_rel = ((core_df["atr"] - valid_df["atr"]).abs() / valid_df["atr"]).max()
        assert rsi_diff > ROUND_ATOL, (
            "core and validated RSI now agree — the documented simple-vs-Wilder "
            "difference no longer holds; update ENGINE_PARITY.md."
        )
        assert atr_rel > EXACT_RTOL, "core and validated ATR now agree — update ENGINE_PARITY.md."
        # Both must still be valid indicators regardless of method.
        assert core_df["rsi"].between(0, 100).all()
        assert valid_df["rsi"].dropna().between(0, 100).all()
        assert (core_df["atr"] > 0).all()
        assert (valid_df["atr"] > 0).all()


# ── 4. Cash conservation: neither engine leaks cash ────────────────────────────


class TestCashConservation:
    """When the account is flat at the end of a run, realised equity must equal
    initial capital plus the sum of realised per-trade net PnL — for *both*
    engines. A mismatch means a silent cash leak / double-count."""

    def test_core_conserves_cash(self, fixture_df):
        r = _run_core(fixture_df)
        assert r["n_trades"] > 0
        assert r["final_equity"] == pytest.approx(10_000.0 + r["sum_net_pnl"], rel=EXACT_RTOL)

    def test_validated_conserves_cash(self, fixture_df):
        r = _run_validated(fixture_df)
        assert r["n_trades"] > 0
        # Compared against the raw float curve (run_backtest force-closes any
        # open position at end-of-data, so the account is flat).
        assert r["final_equity"] == pytest.approx(10_000.0 + r["sum_net_pnl"], rel=1e-6)


# ── 5. End-to-end: measure & bound the (intentional) strategy divergence ───────


class TestEndToEndDivergence:
    """The engines implement different entry filters and a different cost model,
    so their headline numbers differ on the same OHLCV. This is intentional.
    These tests assert each engine independently produces *coherent* metrics and
    record the divergence — they deliberately do NOT assert <0.1% parity, which
    would be false (see the module docstring)."""

    def test_both_engines_produce_coherent_metrics(self, fixture_df):
        for name, r in (("core", _run_core(fixture_df)), ("validated", _run_validated(fixture_df))):
            assert r["n_trades"] > 0, f"{name}: took no trades on the fixture"
            assert np.isfinite(r["total_return_pc"]), f"{name}: non-finite return"
            assert np.isfinite(r["sharpe"]), f"{name}: non-finite sharpe"
            assert 0.0 <= r["max_dd_pc"] <= 100.0, f"{name}: max_dd out of range"

    def test_metrics_dicts_are_shape_compatible(self, fixture_df):
        """Both normalised metrics dicts expose the same headline keys, so a
        caller (e.g. the dashboard) could read either engine without a KeyError.
        This is API parity, not value parity."""
        keys = {"n_trades", "total_return_pc", "sharpe", "max_dd_pc", "final_equity"}
        assert keys <= set(_run_core(fixture_df))
        assert keys <= set(_run_validated(fixture_df))

    def test_divergence_is_real_and_reported(self, fixture_df, capsys):
        """Confirm the two engines genuinely diverge (i.e. they are not
        accidentally the same code path) and print the comparison so the
        divergence is visible in CI logs."""
        core = _run_core(fixture_df)
        valid = _run_validated(fixture_df)
        with capsys.disabled():
            print("\n  ── dual-engine divergence (same OHLCV, intentional) ──")
            print(f"  {'metric':<16}{'core':>14}{'validated':>14}")
            for k in ("n_trades", "total_return_pc", "sharpe", "max_dd_pc", "final_equity"):
                print(f"  {k:<16}{core[k]:>14.4f}{valid[k]:>14.4f}")
        # Engines must NOT be identical — that would mean one silently shadows
        # the other. At least one headline metric differs materially.
        differs = any(
            abs(core[k] - valid[k]) > ROUND_ATOL for k in ("total_return_pc", "sharpe", "max_dd_pc")
        )
        assert differs, (
            "core and validated engines produced identical headline metrics — "
            "they are supposed to be independent implementations."
        )
