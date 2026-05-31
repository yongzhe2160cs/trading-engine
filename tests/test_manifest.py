"""Tests for data.manifest — the versioned cache manifest."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from data import manifest

from tests._ohlcv_fixtures import make_ohlcv


def _epoch_ms(index):
    # Resolution-independent epoch-ms (index .astype("int64") units vary by
    # pandas version / index resolution, which silently corrupts timestamps).
    return (index - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta("1ms")


def _write_csv(cache_dir, symbol, df, interval="1h"):
    """Write a frame in the download_binance on-disk convention (epoch-ms ts)."""
    out = df.copy()
    out.insert(0, "timestamp", _epoch_ms(out.index))
    path = cache_dir / f"{symbol}_{interval}.csv"
    out.to_csv(path, index=False)
    return path


def _write_parquet(cache_dir, symbol, df, interval="1h"):
    path = cache_dir / f"{symbol}_{interval}.parquet"
    df.to_parquet(path)
    return path


GEN_AT = "2026-01-01T00:00:00+00:00"


def test_build_manifest_basic(tmp_path):
    _write_csv(tmp_path, "BTC_USDT_USDT", make_ohlcv(n=100, seed=1))
    _write_csv(tmp_path, "ETH_USDT_USDT", make_ohlcv(n=200, seed=2))

    m = manifest.build_manifest(tmp_path, interval="1h", generated_at=GEN_AT)
    assert m["manifest_version"] == manifest.MANIFEST_VERSION
    assert m["generated_at"] == GEN_AT
    assert m["n_datasets"] == 2
    assert m["n_unhealthy"] == 0
    symbols = {d["symbol"] for d in m["datasets"]}
    assert symbols == {"BTC_USDT_USDT", "ETH_USDT_USDT"}

    btc = next(d for d in m["datasets"] if d["symbol"] == "BTC_USDT_USDT")
    assert btc["rows"] == 100
    assert btc["quality"]["ok"] is True
    assert "sha256" in btc
    assert btc["format"] == "csv"


def test_no_hash_omits_sha(tmp_path):
    _write_csv(tmp_path, "BTC_USDT_USDT", make_ohlcv(n=50))
    m = manifest.build_manifest(tmp_path, generated_at=GEN_AT, with_hash=False)
    assert "sha256" not in m["datasets"][0]


def test_unhealthy_dataset_flagged(tmp_path):
    df = make_ohlcv(n=50)
    df.iloc[10, df.columns.get_loc("close")] = float("nan")
    _write_csv(tmp_path, "BAD_USDT_USDT", df)
    m = manifest.build_manifest(tmp_path, generated_at=GEN_AT)
    assert m["n_unhealthy"] == 1
    assert m["datasets"][0]["quality"]["ok"] is False
    assert m["datasets"][0]["quality"]["n_errors"] >= 1


def test_write_and_load_roundtrip(tmp_path):
    _write_csv(tmp_path, "BTC_USDT_USDT", make_ohlcv(n=30))
    m = manifest.build_manifest(tmp_path, generated_at=GEN_AT)
    path = manifest.write_manifest(m, tmp_path)
    assert path.exists()
    loaded = manifest.load_manifest(tmp_path)
    assert loaded == json.loads(path.read_text())
    assert loaded["n_datasets"] == 1


def test_load_manifest_missing_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        manifest.load_manifest(tmp_path)


def test_parquet_preferred_over_csv(tmp_path):
    df = make_ohlcv(n=40)
    _write_csv(tmp_path, "BTC_USDT_USDT", df)
    _write_parquet(tmp_path, "BTC_USDT_USDT", df)
    m = manifest.build_manifest(tmp_path, generated_at=GEN_AT)
    # Only one entry per symbol; parquet wins.
    assert m["n_datasets"] == 1
    assert m["datasets"][0]["format"] == "parquet"


def test_parquet_roundtrip_reads_index(tmp_path):
    df = make_ohlcv(n=40)
    _write_parquet(tmp_path, "SOL_USDT_USDT", df)
    m = manifest.build_manifest(tmp_path, generated_at=GEN_AT)
    entry = m["datasets"][0]
    assert entry["rows"] == 40
    assert entry["quality"]["ok"] is True


def test_stale_datasets_detection(tmp_path):
    # Newest bar of make_ohlcv(start=2022-01-01) is early Jan 2022.
    _write_csv(tmp_path, "OLD_USDT_USDT", make_ohlcv(n=100))
    m = manifest.build_manifest(tmp_path, generated_at=GEN_AT)
    stale = manifest.stale_datasets(m, max_age_hours=24, now="2026-01-01T00:00:00+00:00")
    assert len(stale) == 1
    # With a tiny window measured from its own end, nothing is stale.
    end = m["datasets"][0]["end"]
    fresh = manifest.stale_datasets(m, max_age_hours=1, now=end)
    assert fresh == []


def test_stale_datasets_handles_missing_end():
    m = {"datasets": [{"symbol": "X", "end": None}]}
    stale = manifest.stale_datasets(m, max_age_hours=24, now="2026-01-01T00:00:00+00:00")
    assert len(stale) == 1


def test_symbol_from_name():
    assert manifest._symbol_from_name("BTC_USDT_USDT_1h.csv", "1h") == "BTC_USDT_USDT"
    assert manifest._symbol_from_name("FOO_1h.parquet", "1h") == "FOO"


def test_cli_writes_manifest(tmp_path, capsys):
    _write_csv(tmp_path, "BTC_USDT_USDT", make_ohlcv(n=30))
    rc = manifest.main(["--cache-dir", str(tmp_path), "--no-hash"])
    assert rc == 0
    assert (tmp_path / manifest.MANIFEST_NAME).exists()
    assert "Wrote" in capsys.readouterr().out


def test_cli_check_detects_missing(tmp_path, capsys):
    _write_csv(tmp_path, "BTC_USDT_USDT", make_ohlcv(n=30))
    rc = manifest.main(["--cache-dir", str(tmp_path), "--check"])
    assert rc == 1
    assert "missing" in capsys.readouterr().err


def test_cli_check_passes_when_current(tmp_path):
    _write_csv(tmp_path, "BTC_USDT_USDT", make_ohlcv(n=30))
    manifest.main(["--cache-dir", str(tmp_path), "--no-hash"])
    rc = manifest.main(["--cache-dir", str(tmp_path), "--no-hash", "--check"])
    assert rc == 0


def test_cli_max_age_flags_stale(tmp_path, capsys):
    _write_csv(tmp_path, "OLD_USDT_USDT", make_ohlcv(n=30))
    rc = manifest.main(["--cache-dir", str(tmp_path), "--no-hash", "--max-age-hours", "1"])
    assert rc == 1
    assert "STALE" in capsys.readouterr().err
