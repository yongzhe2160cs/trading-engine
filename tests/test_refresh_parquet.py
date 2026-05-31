"""Tests for the --parquet option of data.refresh (offline)."""

from __future__ import annotations

import csv

from data import backfill, refresh

STEP = backfill.interval_ms("1h")
START = backfill._to_ms("2022-01-01")


def _write_cache(path, open_ms_list):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["timestamp", "open", "high", "low", "close", "volume"])
        for t in open_ms_list:
            w.writerow([t, 100.0, 101.0, 99.0, 100.0, 10.0])


def _seed_two_symbols(cache_dir):
    opens = [START + i * STEP for i in range(10)]
    _write_cache(cache_dir / "BTC_USDT_USDT_1h.csv", opens)
    _write_cache(cache_dir / "ETH_USDT_USDT_1h.csv", opens)
    return opens


def test_parquet_flag_converts_each_csv(tmp_path):
    _seed_two_symbols(tmp_path)
    res = refresh.refresh(
        ["BTC_USDT_USDT", "ETH_USDT_USDT"],
        cache_dir=tmp_path,
        do_backfill=False,
        parquet=True,
    )
    assert res.parquet_converted == 2
    assert (tmp_path / "BTC_USDT_USDT_1h.parquet").exists()
    assert (tmp_path / "ETH_USDT_USDT_1h.parquet").exists()
    assert res.ok


def test_no_parquet_flag_leaves_no_parquet(tmp_path):
    _seed_two_symbols(tmp_path)
    res = refresh.refresh(
        ["BTC_USDT_USDT", "ETH_USDT_USDT"],
        cache_dir=tmp_path,
        do_backfill=False,
    )
    assert res.parquet_converted == 0
    assert not list(tmp_path.glob("*.parquet"))


def test_parquet_to_dict_key(tmp_path):
    _seed_two_symbols(tmp_path)
    res = refresh.refresh(["BTC_USDT_USDT"], cache_dir=tmp_path, do_backfill=False, parquet=True)
    d = res.to_dict()
    assert "parquet_converted" in d
    assert d["parquet_converted"] == 2  # convert_all globs the whole cache dir


def test_parquet_overwrites_existing(tmp_path):
    _seed_two_symbols(tmp_path)
    # First conversion.
    refresh.refresh(["BTC_USDT_USDT"], cache_dir=tmp_path, do_backfill=False, parquet=True)
    pq = tmp_path / "BTC_USDT_USDT_1h.parquet"
    first_mtime = pq.stat().st_mtime_ns
    # overwrite=True means a second refresh rewrites it (no stale parquet).
    res = refresh.refresh(["BTC_USDT_USDT"], cache_dir=tmp_path, do_backfill=False, parquet=True)
    assert res.parquet_converted == 2
    assert pq.stat().st_mtime_ns >= first_mtime


def test_cli_parquet(tmp_path, capsys):
    _seed_two_symbols(tmp_path)
    rc = refresh.main(
        ["--check", "--cache-dir", str(tmp_path), "--symbols", "BTCUSDT", "--parquet"]
    )
    assert rc == 0
    assert (tmp_path / "BTC_USDT_USDT_1h.parquet").exists()
    assert "parquet: converted" in capsys.readouterr().out


def test_cli_without_parquet_silent(tmp_path, capsys):
    _seed_two_symbols(tmp_path)
    rc = refresh.main(["--check", "--cache-dir", str(tmp_path), "--symbols", "BTCUSDT"])
    assert rc == 0
    assert not list(tmp_path.glob("*.parquet"))
    assert "parquet:" not in capsys.readouterr().out
