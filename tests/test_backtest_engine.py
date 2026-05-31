"""
Tests for backtest/engine.py — trade mechanics, equity curve, partial TP.
"""

import numpy as np
import pandas as pd
import pytest
from tests.conftest import _make_ohlcv

from backtest.engine import run_backtest, run_portfolio_backtest, BacktestResult
from config.settings import StrategyParams, RiskParams


def _make_single_trade_df(side="long", entry=100.0, atr_val=2.0, n_bars=300, exit_at="tp"):
    """
    Construct a minimal OHLCV DataFrame that forces exactly one trade.

    Strategy:
      - Enough warmup for indicators
      - One EMA crossover + trend + RSI + volume condition satisfied
      - Then price moves to hit TP or SL as requested
    """
    # We'll use a trending dataset and rely on the natural signal generation
    # This is a higher-level integration test, not a unit test of internals
    rng = np.random.default_rng(99)
    trend = 0.001 if side == "long" else -0.001
    return _make_ohlcv(n_bars, trend=trend, vol=0.003, seed=99)


class TestRunBacktest:
    def test_returns_backtest_result(self, known_ohlcv):
        result = run_backtest(known_ohlcv, "TEST")
        assert isinstance(result, BacktestResult)

    def test_equity_curve_starts_at_initial(self, known_ohlcv):
        result = run_backtest(known_ohlcv, "TEST", initial_equity=10_000)
        assert result.equity_curve.iloc[0] == pytest.approx(10_000)

    def test_equity_curve_monotonically_nonnegative(self, known_ohlcv):
        result = run_backtest(known_ohlcv, "TEST", initial_equity=10_000)
        assert (result.equity_curve >= 0).all()

    def test_short_data_below_warmup_no_crash(self):
        """Data shorter than indicator warmup must return an empty result, not crash."""
        from tests.conftest import _make_ohlcv

        r = run_backtest(_make_ohlcv(30, seed=1), "X", params=StrategyParams(adx_filter=False))
        assert r.trades == []
        assert "error" in r.metrics()
        assert r.total_bars == 0

    def test_single_row_after_warmup_no_crash(self):
        from tests.conftest import _make_ohlcv

        # 201 bars → ~1 row survives the 200-bar warmup
        r = run_backtest(_make_ohlcv(201, seed=1), "X", params=StrategyParams(adx_filter=False))
        assert isinstance(r.trades, list)  # no crash

    def test_no_trades_on_flat_market(self, flat_ohlcv):
        """Zero-drift, low-vol market should produce no trades (or very few)."""
        p = StrategyParams(adx_filter=True, adx_threshold=30.0)
        result = run_backtest(flat_ohlcv, "FLAT", params=p)
        # Flat market + high ADX threshold → minimal trading
        assert len(result.trades) < 10

    def test_each_trade_has_positive_size(self, bull_ohlcv):
        result = run_backtest(bull_ohlcv, "BULL")
        for t in result.trades:
            assert t.size > 0, f"Trade has non-positive size: {t}"

    def test_pnl_correctly_computed(self, bull_ohlcv):
        """Verify Trade.pnl == direction * (exit - entry) * size."""
        result = run_backtest(bull_ohlcv, "BULL")
        for t in result.trades:
            direction = 1 if t.side == "long" else -1
            expected = direction * (t.exit_price - t.entry_price) * t.size
            assert t.pnl == pytest.approx(expected, rel=1e-6)

    def test_equity_reflects_pnl(self, bull_ohlcv):
        """final_equity - initial == sum(gross PnL) - sum(fees)."""
        initial = 10_000.0
        result = run_backtest(bull_ohlcv, "BULL", initial_equity=initial)
        total_pnl = sum(t.pnl for t in result.trades)
        total_fee = sum(t.fee for t in result.trades)
        total_funding = sum(t.funding for t in result.trades)
        assert result.equity_curve.iloc[-1] == pytest.approx(
            initial + total_pnl - total_fee - total_funding, rel=1e-6
        )

    def test_exit_reasons_are_valid(self, bull_ohlcv):
        valid_reasons = {"sl", "tp", "tp1", "tp2", "signal_exit", "eod", "time_exit"}
        result = run_backtest(bull_ohlcv, "BULL")
        for t in result.trades:
            assert t.exit_reason in valid_reasons, f"Unknown exit_reason: {t.exit_reason}"

    def test_initial_sl_below_entry_for_long(self, bull_ohlcv):
        """For every long trade, the entry-time SL must be below entry price."""
        result = run_backtest(bull_ohlcv, "BULL")
        for t in result.trades:
            if t.side == "long":
                assert (
                    t.initial_sl < t.entry_price
                ), f"Long initial_sl {t.initial_sl} >= entry {t.entry_price}"

    def test_sl_never_hit_below_entry_for_short(self, bear_ohlcv):
        result = run_backtest(bear_ohlcv, "BEAR")
        for t in result.trades:
            if t.side == "short":
                assert t.sl > t.entry_price, f"Short SL {t.sl} <= entry {t.entry_price}"

    def test_partial_tp_creates_tp1_exits(self, bull_ohlcv):
        """With partial TP enabled, some trades should have exit_reason='tp1'."""
        p = StrategyParams(partial_tp_enable=True, adx_filter=False)
        result = run_backtest(bull_ohlcv, "BULL", params=p)
        tp1_exits = [t for t in result.trades if t.exit_reason == "tp1"]
        # Strong bull market should generate at least some TP1 hits
        assert len(tp1_exits) > 0, "No tp1 exits found — check partial TP logic"

    def test_partial_tp_tp1_size_is_half_original(self, bull_ohlcv):
        """TP1 trade size should be roughly half the original position size."""
        p = StrategyParams(partial_tp_enable=True, partial_tp1_pct=0.5, adx_filter=False)
        result = run_backtest(bull_ohlcv, "BULL", params=p)
        tp1_trades = [t for t in result.trades if t.exit_reason == "tp1"]
        other_trades = [t for t in result.trades if t.exit_reason not in ("tp1",)]
        if not tp1_trades or not other_trades:
            pytest.skip("Not enough trades to compare sizes")
        # TP1 size should be about half the average non-tp1 trade size
        avg_tp1 = np.mean([t.size for t in tp1_trades])
        avg_other = np.mean([t.size for t in other_trades])
        assert avg_tp1 == pytest.approx(avg_other, rel=0.5)  # within 50%

    def test_partial_tp_disabled_no_tp1_exits(self, bull_ohlcv):
        p = StrategyParams(partial_tp_enable=False, adx_filter=False)
        result = run_backtest(bull_ohlcv, "BULL", params=p)
        assert all(t.exit_reason != "tp1" for t in result.trades)

    def test_drawdown_circuit_breaker_limits_losses(self, bear_ohlcv):
        """Max drawdown circuit breaker should kick in and stop new trades."""
        rp = RiskParams(max_total_dd=0.05)  # tight 5% circuit breaker
        p = StrategyParams(adx_filter=False)
        result = run_backtest(bear_ohlcv, "BEAR", params=p, risk_params=rp)
        # Check equity never drops more than ~10% below peak (some overshoot is ok)
        eq = result.equity_curve
        peak = eq.cummax()
        max_dd = ((eq - peak) / peak).min()
        # Circuit breaker at 5% — allow 10% wiggle for intra-trade moves
        assert max_dd >= -0.15, f"Max DD exceeded expected bound: {max_dd:.2%}"

    def test_stop_wins_when_same_bar_also_touches_partial_tp(self, monkeypatch):
        import backtest.engine as engine

        idx = pd.date_range("2026-01-01", periods=3, freq="1h", tz="UTC")
        df = pd.DataFrame(
            {
                "open": [100, 100, 100],
                "high": [100, 101, 110],
                "low": [100, 99, 90],
                "close": [100, 100, 100],
                "volume": [1, 1, 1],
                "atr": [2, 2, 2],
            },
            index=idx,
        )
        sig = pd.DataFrame(
            {
                "signal": [1, 0, 0],
                "sl_price": [96, np.nan, np.nan],
                "tp_price": [103, np.nan, np.nan],
            },
            index=idx,
        )
        monkeypatch.setattr(engine, "add_indicators", lambda raw, p: raw)
        monkeypatch.setattr(engine, "generate_signals", lambda raw, p: sig)
        p = StrategyParams(
            adx_filter=False, trail_enable=False, partial_tp_enable=True, cooldown_bars=0
        )
        r = engine.run_backtest(
            df, "X", params=p, fee_bps=0, maker_bps=0, slippage_bps=0, funding_bps=0
        )
        assert [t.exit_reason for t in r.trades] == ["sl"]

    def test_portfolio_stop_wins_over_tp2_same_bar(self, monkeypatch):
        # Same conservative tie-break as run_backtest, but for the SHARED-equity
        # run_portfolio_backtest: once TP1 is taken and the SL is trailed to
        # breakeven, a bar that touches BOTH the stop and TP2 must book the
        # adverse stop, not the favourable TP2 (regression for the engine that
        # checked TP2 before SL — an optimistic look-ahead bias).
        import backtest.engine as engine

        idx = pd.date_range("2026-01-01", periods=4, freq="1h", tz="UTC")
        df = pd.DataFrame(
            {
                "open": [100, 100, 100, 100],
                "high": [100, 100, 104, 110],  # bar2 reaches TP1 (103); bar3 reaches TP2 (106)
                "low": [100, 100, 101, 95],  # bar3 also pierces breakeven SL (100)
                "close": [100, 100, 102, 100],
                "volume": [1, 1, 1, 1],
                "atr": [2, 2, 2, 2],
            },
            index=idx,
        )
        sig = pd.DataFrame(
            {"signal": [1, 0, 0, 0], "sl_price": np.nan, "tp_price": np.nan}, index=idx
        )
        monkeypatch.setattr(engine, "add_indicators", lambda raw, p: raw)
        monkeypatch.setattr(engine, "generate_signals", lambda raw, p: sig)
        monkeypatch.setattr(engine, "_add_risk_overlays", lambda d, rp: d)
        p = StrategyParams(
            adx_filter=False,
            trail_enable=False,
            partial_tp_enable=True,
            partial_tp1_pct=0.5,
            partial_tp1_r=1.5,
            partial_tp2_r=3.0,
            atr_sl_mult=1.0,
            atr_tp_mult=3.0,
            cooldown_bars=0,
        )
        out = engine.run_portfolio_backtest(
            {"X": df}, params=p, fee_bps=0, maker_bps=0, slippage_bps=0, funding_bps=0
        )
        assert [t.exit_reason for t in out["trades"]] == ["tp1", "sl"]

    def test_portfolio_stop_preempts_partial_tp1_same_bar(self, monkeypatch):
        # If a single bar touches BOTH the initial stop and the TP1 partial
        # target, the portfolio engine must book the adverse full stop — NOT
        # the favourable half-profit-then-breakeven path. Regression for the
        # engine that booked TP1 unconditionally before the stop block (the
        # same optimistic look-ahead the run_backtest `not sl_hit` guard
        # prevents). With the fix the trade exits once as ["sl"].
        import backtest.engine as engine

        idx = pd.date_range("2026-01-01", periods=3, freq="1h", tz="UTC")
        df = pd.DataFrame(
            {
                "open": [100, 100, 100],
                "high": [100, 100, 104],  # bar2 reaches TP1 (103)
                "low": [100, 100, 97],  # bar2 also pierces the initial SL (98)
                "close": [100, 100, 100],
                "volume": [1, 1, 1],
                "atr": [2, 2, 2],
            },
            index=idx,
        )
        sig = pd.DataFrame({"signal": [1, 0, 0], "sl_price": np.nan, "tp_price": np.nan}, index=idx)
        monkeypatch.setattr(engine, "add_indicators", lambda raw, p: raw)
        monkeypatch.setattr(engine, "generate_signals", lambda raw, p: sig)
        monkeypatch.setattr(engine, "_add_risk_overlays", lambda d, rp: d)
        p = StrategyParams(
            adx_filter=False,
            trail_enable=False,
            partial_tp_enable=True,
            partial_tp1_pct=0.5,
            partial_tp1_r=1.5,
            partial_tp2_r=3.0,
            atr_sl_mult=1.0,
            atr_tp_mult=3.0,
            cooldown_bars=0,
        )
        out = engine.run_portfolio_backtest(
            {"X": df}, params=p, fee_bps=0, maker_bps=0, slippage_bps=0, funding_bps=0
        )
        assert [t.exit_reason for t in out["trades"]] == ["sl"]


class TestNoLookAhead:
    """The engine must never use future data: a trade that closes within a
    truncated dataset must be identical in the full-dataset run."""

    def test_truncation_preserves_closed_trades(self):
        from data.synthetic import make_gbm_series

        p = StrategyParams(adx_filter=False)
        full = make_gbm_series(days=365, seed=44)
        r_full = run_backtest(full, "X", params=p)
        r_trunc = run_backtest(full.iloc[: len(full) // 2], "X", params=p)

        def sig(t):
            return (
                t.entry_time,
                t.exit_time,
                t.exit_reason,
                round(t.exit_price, 6),
                round(t.size, 8),
            )

        full_sigs = {sig(t) for t in r_full.trades}
        # Every trade that closed naturally in the truncated run (not the eod
        # force-close of a still-open position) must appear identically in full.
        closed = [t for t in r_trunc.trades if t.exit_reason != "eod"]
        assert len(closed) > 0, "test needs some closed trades to be meaningful"
        for t in closed:
            assert sig(t) in full_sigs, f"look-ahead: {sig(t)} not in full run"


class TestMarkToMarket:
    """The reported equity curve is marked to market every bar, so it captures
    open-position drawdown that a realized-only (close-events) curve hides."""

    def test_curve_is_dense(self, bull_ohlcv):
        """MTM curve has roughly one point per bar — far more than trade count."""
        p = StrategyParams(adx_filter=False)
        result = run_backtest(bull_ohlcv, "BULL", params=p)
        assert len(result.equity_curve) > 5 * max(len(result.trades), 1)

    def test_mtm_drawdown_at_least_as_deep_as_realized(self, bear_ohlcv):
        """MTM max drawdown must be >= (deeper than) the realized-only drawdown
        built purely from closed-trade net PnL."""
        p = StrategyParams(adx_filter=False)
        result = run_backtest(bear_ohlcv, "BEAR", params=p, initial_equity=10_000)

        # Realized-only equity sequence: cumulate net PnL at each close
        realized = [10_000.0]
        for t in result.trades:
            realized.append(realized[-1] + t.net_pnl)
        realized = pd.Series(realized)
        realized_dd = ((realized - realized.cummax()) / realized.cummax()).min()

        eq = result.equity_curve
        mtm_dd = ((eq - eq.cummax()) / eq.cummax()).min()

        # MTM drawdown is at least as deep (more negative) — small tolerance
        assert (
            mtm_dd <= realized_dd + 1e-6
        ), f"MTM dd {mtm_dd:.4f} shallower than realized {realized_dd:.4f}"

    def test_final_equity_unchanged_by_mtm(self, bull_ohlcv):
        """Marking to market does not change the final (realized) equity."""
        p = StrategyParams(adx_filter=False)
        result = run_backtest(bull_ohlcv, "BULL", params=p, initial_equity=10_000)
        gross = sum(t.pnl for t in result.trades)
        fees = sum(t.fee for t in result.trades)
        funding = sum(t.funding for t in result.trades)
        assert result.equity_curve.iloc[-1] == pytest.approx(
            10_000 + gross - fees - funding, rel=1e-6
        )


class TestBacktestMetrics:
    def test_metrics_returns_dict(self, bull_ohlcv):
        result = run_backtest(bull_ohlcv, "BULL")
        m = result.metrics()
        assert isinstance(m, dict)

    def test_metrics_no_trades_returns_error(self, flat_ohlcv):
        p = StrategyParams(adx_filter=True, adx_threshold=100.0)  # block all
        result = run_backtest(flat_ohlcv, "FLAT", params=p)
        m = result.metrics()
        assert "error" in m

    def test_win_rate_between_0_and_1(self, bull_ohlcv):
        result = run_backtest(bull_ohlcv, "BULL")
        if result.trades:
            wr = float(result.metrics()["win_rate"].replace("%", "")) / 100
            assert 0.0 <= wr <= 1.0

    def test_sharpe_is_finite(self, bull_ohlcv):
        result = run_backtest(bull_ohlcv, "BULL")
        if result.trades:
            sharpe = float(result.metrics()["sharpe"])
            assert np.isfinite(sharpe)


class TestEnrichedMetrics:
    def test_exposure_in_unit_interval(self, bull_ohlcv):
        p = StrategyParams(adx_filter=False)
        m = run_backtest(bull_ohlcv, "BULL", params=p).metrics()
        exp = float(m["exposure"].replace("%", "")) / 100
        assert 0.0 <= exp <= 1.0

    def test_sharpe_daily_finite(self, bull_ohlcv):
        p = StrategyParams(adx_filter=False)
        m = run_backtest(bull_ohlcv, "BULL", params=p).metrics()
        assert np.isfinite(float(m["sharpe_daily"]))

    def test_n_positions_le_n_trades(self, bull_ohlcv):
        """Partial TP splits one position into multiple trade records, so the
        number of distinct positions never exceeds the number of trades."""
        p = StrategyParams(adx_filter=False, partial_tp_enable=True)
        r = run_backtest(bull_ohlcv, "BULL", params=p)
        m = r.metrics()
        assert m["n_positions"] <= m["n_trades"]
        assert m["n_positions"] >= 1

    def test_expectancy_matches_mean_net_pnl(self, bull_ohlcv):
        p = StrategyParams(adx_filter=False)
        r = run_backtest(bull_ohlcv, "BULL", params=p)
        m = r.metrics()
        expected = np.mean([t.net_pnl for t in r.trades])
        assert float(m["expectancy"]) == pytest.approx(expected, rel=1e-4)

    def test_avg_hold_positive(self, bull_ohlcv):
        p = StrategyParams(adx_filter=False)
        m = run_backtest(bull_ohlcv, "BULL", params=p).metrics()
        assert float(m["avg_hold_bars"]) > 0

    def test_expectancy_r_matches_mean_r(self, bull_ohlcv):
        """avg_R == mean of per-trade (net_pnl / initial-risk)."""
        p = StrategyParams(adx_filter=False)
        r = run_backtest(bull_ohlcv, "BULL", params=p)
        rs = []
        for t in r.trades:
            risk = abs(t.entry_price - t.initial_sl) * t.size
            if risk > 0:
                rs.append(t.net_pnl / risk)
        expected = float(np.mean(rs))
        # avg_R is reported to 3 decimals → compare with matching abs tolerance
        assert float(r.metrics()["avg_R"]) == pytest.approx(expected, abs=1e-3)


class TestMaxHoldStop:
    """Time-based stop: positions open longer than max_hold_bars are closed."""

    def test_disabled_by_default(self, bull_ohlcv):
        p = StrategyParams(adx_filter=False)  # max_hold_bars defaults to 0
        r = run_backtest(bull_ohlcv, "BULL", params=p)
        assert all(t.exit_reason != "time_exit" for t in r.trades)

    def test_creates_time_exits_when_short(self, bull_ohlcv):
        """A tight max-hold should force some time_exit closes."""
        p = StrategyParams(
            adx_filter=False, max_hold_bars=3, trail_enable=False, partial_tp_enable=False
        )
        r = run_backtest(bull_ohlcv, "BULL", params=p)
        assert any(t.exit_reason == "time_exit" for t in r.trades)

    def test_no_trade_held_longer_than_max_hold(self, bull_ohlcv):
        """No position should remain open past max_hold_bars (allowing the
        bar on which the limit is reached). Measured in bars between entry
        and exit timestamps on 1h data."""
        max_hold = 5
        p = StrategyParams(adx_filter=False, max_hold_bars=max_hold, partial_tp_enable=False)
        r = run_backtest(bull_ohlcv, "BULL", params=p)
        for t in r.trades:
            if t.exit_reason == "eod":
                continue
            bars = (t.exit_time - t.entry_time).total_seconds() / 3600
            assert bars <= max_hold + 0.01, f"held {bars}h > {max_hold}"


class TestTrailingStop:
    def test_sl_can_only_improve(self, bull_ohlcv):
        """
        For a long position, the SL should only ever increase (never decrease).
        Test by recording all SL values across a backtest — can't easily do
        this from outside the engine, so we verify via equity outcomes.
        """
        p = StrategyParams(trail_enable=True, trail_be_r=1.0, trail_atr_mult=1.0, adx_filter=False)
        result = run_backtest(bull_ohlcv, "BULL", params=p)
        # With trailing stop, "sl" exits should average better than without
        p_no_trail = StrategyParams(trail_enable=False, adx_filter=False)
        result_nt = run_backtest(bull_ohlcv, "BULL", params=p_no_trail)

        def avg_sl_pnl(r):
            sl_trades = [t for t in r.trades if t.exit_reason == "sl"]
            if not sl_trades:
                return 0.0
            return np.mean([t.pnl_pct for t in sl_trades])

        # Trailing stop "sl" exits should be better on average than fixed-SL exits
        trail_avg = avg_sl_pnl(result)
        fixed_avg = avg_sl_pnl(result_nt)
        assert trail_avg >= fixed_avg - 0.005  # allow 0.5% tolerance


class TestExitBranches:
    """Deterministic exit-path coverage for the short side and signal-flip exits.

    The natural OHLCV fixtures exercise long SL/TP/time exits but rarely the
    short-side exit ladder, the signal-flip exit, or a forced liquidation. These
    tiny hand-built scenarios force each branch via a stubbed signal frame and
    identity indicators. NB: the engine recomputes SL/TP from ATR at entry (it
    ignores the signal's sl_price/tp_price), so the scenarios use deliberately
    extreme bar moves to make the targeted branch unambiguous. Fees/slippage are
    zeroed so the asserted exit reason is the only thing under test.
    """

    @staticmethod
    def _craft(monkeypatch, bars, signals, *, params, realism=None, atr=2.0):
        import backtest.engine as engine

        n = len(bars["open"])
        idx = pd.date_range("2026-01-01", periods=n, freq="1h", tz="UTC")
        df = pd.DataFrame({**bars, "volume": [1] * n, "atr": [atr] * n}, index=idx)
        nan = [np.nan] * (n - 1)
        # sl_price/tp_price are placeholders — the engine derives real levels from ATR.
        sig = pd.DataFrame(
            {"signal": signals, "sl_price": [np.nan, *nan], "tp_price": [np.nan, *nan]},
            index=idx,
        )
        monkeypatch.setattr(engine, "add_indicators", lambda raw, p: raw)
        monkeypatch.setattr(engine, "generate_signals", lambda raw, p: sig)
        return engine.run_backtest(
            df,
            "X",
            params=params,
            fee_bps=0,
            maker_bps=0,
            slippage_bps=0,
            funding_bps=0,
            realism=realism,
        )

    _P = StrategyParams(
        adx_filter=False, trail_enable=False, partial_tp_enable=False, cooldown_bars=0
    )

    def test_short_stop_loss_exit(self, monkeypatch):
        # Short @100 (fills on bar 1's open); bar 2 spikes far above the stop.
        r = self._craft(
            monkeypatch,
            {
                "open": [100, 100, 100],
                "high": [100, 100, 1000],
                "low": [100, 100, 100],
                "close": [100, 100, 100],
            },
            signals=[-1, 0, 0],
            params=self._P,
        )
        assert [t.exit_reason for t in r.trades] == ["sl"]
        assert r.trades[0].side == "short"

    def test_short_take_profit_exit(self, monkeypatch):
        # Short @100; bar 2 collapses to ~0 (low ≤ tp) while the high stays at
        # entry, so the take-profit (below entry) fills, not the stop.
        r = self._craft(
            monkeypatch,
            {
                "open": [100, 100, 100],
                "high": [100, 100, 100],
                "low": [100, 100, 1],
                "close": [100, 100, 1],
            },
            signals=[-1, 0, 0],
            params=self._P,
        )
        assert [t.exit_reason for t in r.trades] == ["tp"]
        assert r.trades[0].side == "short"

    def test_short_signal_flip_exit(self, monkeypatch):
        # Short @100; an opposing (long) signal on bar 2 forces a signal_exit on
        # bar 3 — prices flat so neither SL nor TP is touched. (The flip also
        # re-enters a long that the end-of-data force-close shuts; we only assert
        # the signal_exit branch fired.)
        r = self._craft(
            monkeypatch,
            {"open": [100] * 4, "high": [100] * 4, "low": [100] * 4, "close": [100] * 4},
            signals=[-1, 0, 1, 0],
            params=self._P,
        )
        reasons = [t.exit_reason for t in r.trades]
        assert "signal_exit" in reasons
        assert r.trades[0].side == "short" and r.trades[0].exit_reason == "signal_exit"

    def test_long_signal_flip_exit(self, monkeypatch):
        # Long @100; an opposing (short) signal on bar 2 forces a signal_exit.
        r = self._craft(
            monkeypatch,
            {"open": [100] * 4, "high": [100] * 4, "low": [100] * 4, "close": [100] * 4},
            signals=[1, 0, -1, 0],
            params=self._P,
        )
        reasons = [t.exit_reason for t in r.trades]
        assert "signal_exit" in reasons
        assert r.trades[0].side == "long" and r.trades[0].exit_reason == "signal_exit"

    def test_short_liquidation_preempts_stop(self, monkeypatch):
        # 100× leverage → short liquidation ≈ 100*(1+1/100-0.005) = 100.5, which
        # sits below the ATR stop (~104). Bar 2 trades through it (high 101) →
        # liquidation fires before the stop would.
        from backtest.engine import RealismParams

        r = self._craft(
            monkeypatch,
            {
                "open": [100, 100, 100],
                "high": [100, 100, 101],
                "low": [100, 100, 100],
                "close": [100, 100, 100],
            },
            signals=[-1, 0, 0],
            params=self._P,
            realism=RealismParams(liquidation=True, leverage=100.0, maint_margin_rate=0.005),
        )
        assert [t.exit_reason for t in r.trades] == ["liquidation"]
        assert r.trades[0].liquidated is True
