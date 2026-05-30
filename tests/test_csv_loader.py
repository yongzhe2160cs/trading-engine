"""
Tests for data/csv_loader.py — robust OHLCV ingestion without ccxt.
"""
import numpy as np
import pandas as pd
import pytest

from data.csv_loader import load_ohlcv_csv, load_multiple_csv


def _write_csv(path, rows, header):
    lines = [",".join(header)] + [",".join(str(x) for x in r) for r in rows]
    path.write_text("\n".join(lines))


class TestLoadOhlcvCsv:
    def test_loads_ms_epoch_standard(self, tmp_path):
        f = tmp_path / "BTC_1h.csv"
        base = 1_700_000_000_000  # ms
        rows = [[base + i * 3_600_000, 100 + i, 101 + i, 99 + i, 100.5 + i, 1000 + i]
                for i in range(5)]
        _write_csv(f, rows, ["timestamp", "open", "high", "low", "close", "volume"])
        df = load_ohlcv_csv(f)
        assert list(df.columns) == ["open", "high", "low", "close", "volume"]
        assert isinstance(df.index, pd.DatetimeIndex)
        assert str(df.index.tz) == "UTC"
        assert len(df) == 5
        # hourly spacing
        assert (df.index[1] - df.index[0]) == pd.Timedelta(hours=1)

    def test_iso_string_timestamps(self, tmp_path):
        f = tmp_path / "x.csv"
        rows = [["2024-01-01T00:00:00Z", 10, 11, 9, 10, 5],
                ["2024-01-01T01:00:00Z", 10, 11, 9, 10, 5]]
        _write_csv(f, rows, ["date", "open", "high", "low", "close", "volume"])
        df = load_ohlcv_csv(f)
        assert len(df) == 2
        assert df.index[0] == pd.Timestamp("2024-01-01T00:00:00Z")

    def test_uppercase_and_alias_columns(self, tmp_path):
        f = tmp_path / "x.csv"
        rows = [[1_700_000_000_000, 10, 11, 9, 10, 5]]
        _write_csv(f, rows, ["Time", "O", "H", "L", "C", "Vol"])
        df = load_ohlcv_csv(f)
        assert list(df.columns) == ["open", "high", "low", "close", "volume"]
        assert df.iloc[0]["high"] == 11

    def test_seconds_epoch(self, tmp_path):
        f = tmp_path / "x.csv"
        rows = [[1_700_000_000, 10, 11, 9, 10, 5],
                [1_700_003_600, 10, 11, 9, 10, 5]]
        _write_csv(f, rows, ["timestamp", "open", "high", "low", "close", "volume"])
        df = load_ohlcv_csv(f)
        assert df.index[0].year == 2023

    def test_sorts_and_dedupes(self, tmp_path):
        f = tmp_path / "x.csv"
        rows = [
            [1_700_003_600_000, 20, 21, 19, 20, 5],   # later, out of order
            [1_700_000_000_000, 10, 11, 9, 10, 5],
            [1_700_000_000_000, 10, 13, 9, 12, 9],    # dup ts → last wins
        ]
        _write_csv(f, rows, ["timestamp", "open", "high", "low", "close", "volume"])
        df = load_ohlcv_csv(f)
        assert len(df) == 2
        assert df.index.is_monotonic_increasing
        assert df.iloc[0]["close"] == 12  # last dup kept

    def test_missing_column_raises(self, tmp_path):
        f = tmp_path / "x.csv"
        rows = [[1_700_000_000_000, 10, 11, 9, 10]]
        _write_csv(f, rows, ["timestamp", "open", "high", "low", "close"])  # no volume
        with pytest.raises(ValueError, match="volume"):
            load_ohlcv_csv(f)

    def test_no_timestamp_raises(self, tmp_path):
        f = tmp_path / "x.csv"
        rows = [[10, 11, 9, 10, 5]]
        _write_csv(f, rows, ["open", "high", "low", "close", "volume"])
        with pytest.raises(ValueError, match="timestamp"):
            load_ohlcv_csv(f)

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_ohlcv_csv(tmp_path / "nope.csv")

    def test_drops_nan_rows(self, tmp_path):
        f = tmp_path / "x.csv"
        rows = [[1_700_000_000_000, 10, 11, 9, 10, 5],
                [1_700_003_600_000, "", 11, 9, 10, 5]]   # bad open
        _write_csv(f, rows, ["timestamp", "open", "high", "low", "close", "volume"])
        df = load_ohlcv_csv(f)
        assert len(df) == 1

    @pytest.mark.parametrize(
        "row",
        [
            [1_700_000_000_000, 0, 11, 9, 10, 5],
            [1_700_000_000_000, 10, 9, 8, 10, 5],
            [1_700_000_000_000, 10, 11, 10.5, 10, 5],
            [1_700_000_000_000, 10, 11, 9, 10, -1],
            [1_700_000_000_000, 10, float("inf"), 9, 10, 5],
        ],
    )
    def test_rejects_invalid_ohlcv_geometry(self, tmp_path, row):
        f = tmp_path / "x.csv"
        _write_csv(f, [row], ["timestamp", "open", "high", "low", "close", "volume"])
        with pytest.raises(ValueError, match="invalid OHLCV"):
            load_ohlcv_csv(f)


class TestRoundTripWithEngine:
    def test_loaded_csv_runs_through_engine(self, tmp_path):
        """A CSV exported from the synthetic generator backtests cleanly."""
        from analysis.benchmark import make_price_series
        from backtest.engine import run_backtest
        from config.settings import StrategyParams

        df = make_price_series(days=120, seed=3)
        f = tmp_path / "SYNTH_1h.csv"
        df.to_csv(f, index_label="timestamp")

        loaded = load_ohlcv_csv(f)
        # values preserved
        assert len(loaded) == len(df)
        np.testing.assert_allclose(loaded["close"].values, df["close"].values, rtol=1e-9)
        # engine runs without error
        r = run_backtest(loaded, "SYNTH", params=StrategyParams(adx_filter=False))
        assert r.equity_curve.iloc[0] == pytest.approx(10_000)


class TestLoadMultiple:
    def test_loads_present_skips_missing(self, tmp_path, capsys):
        rows = [[1_700_000_000_000 + i * 3_600_000, 10, 11, 9, 10, 5] for i in range(3)]
        f = tmp_path / "BTC_USDT_USDT_1h.csv"
        _write_csv(f, rows, ["timestamp", "open", "high", "low", "close", "volume"])
        out = load_multiple_csv(tmp_path, ["BTC/USDT:USDT", "ETH/USDT:USDT"], "1h")
        assert "BTC/USDT:USDT" in out
        assert "ETH/USDT:USDT" not in out
