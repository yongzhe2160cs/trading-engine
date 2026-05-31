"""Tests for data.refresh — the end-to-end cache pipeline runner (offline)."""

from __future__ import annotations

import csv

import pandas as pd

from data import backfill, refresh

STEP = backfill.interval_ms("1h")
START = backfill._to_ms("2022-01-01")


def _row(open_ms, price=100.0):
    # Binance kline: [openTime, o, h, l, c, v, closeTime]
    return [open_ms, price, price + 1, price - 1, price, 10.0, open_ms + STEP]


def _make_fetcher(open_ms_available):
    avail = sorted(open_ms_available)

    def fetch_page(symbol, interval, cursor_ms):
        return [_row(t) for t in avail if t >= cursor_ms][:1000]

    return fetch_page


def _write_cache(path, open_ms_list):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["timestamp", "open", "high", "low", "close", "volume"])
        for t in open_ms_list:
            w.writerow([t, 100.0, 101.0, 99.0, 100.0, 10.0])


# --- backfill + manifest + quality (full run) ---------------------------
def test_refresh_backfills_and_writes_manifest(tmp_path):
    path = tmp_path / "BTC_USDT_USDT_1h.csv"
    _write_cache(path, [START, START + STEP, START + 2 * STEP])
    avail = [START + i * STEP for i in range(5)]
    fetcher = _make_fetcher(avail)

    res = refresh.refresh(
        ["BTC_USDT_USDT"],
        fetch_page=fetcher,
        cache_dir=tmp_path,
        default_start_ms=START,
        now_ms=START + 5 * STEP,
    )
    assert res.updated == {"BTC_USDT_USDT": 2}
    assert res.n_datasets == 1
    assert res.ok
    assert (tmp_path / "manifest.json").exists()
    assert res.manifest_path.endswith("manifest.json")
    # Cache now holds all 5 bars.
    assert backfill.read_cached_open_ms(path) == avail


def test_refresh_requires_fetch_page_when_backfilling(tmp_path):
    import pytest

    with pytest.raises(ValueError, match="requires a fetch_page"):
        refresh.refresh(["BTC_USDT_USDT"], cache_dir=tmp_path, do_backfill=True)


def test_refresh_detects_quality_error(tmp_path):
    # Bar with high < close breaks OHLC ordering -> quality error.
    path = tmp_path / "BTC_USDT_USDT_1h.csv"
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["timestamp", "open", "high", "low", "close", "volume"])
        for i in range(5):
            t = START + i * STEP
            hi = 90.0 if i == 2 else 101.0  # broken bar
            w.writerow([t, 100.0, hi, 99.0, 100.0, 10.0])

    res = refresh.refresh(
        ["BTC_USDT_USDT"],
        cache_dir=tmp_path,
        do_backfill=False,
    )
    assert not res.ok
    assert "BTC_USDT_USDT" in res.quality_errors
    assert "high_not_max" in res.quality_errors["BTC_USDT_USDT"]


# --- check mode (no fetch) ----------------------------------------------
def test_check_mode_clean(tmp_path):
    path = tmp_path / "BTC_USDT_USDT_1h.csv"
    _write_cache(path, [START + i * STEP for i in range(10)])
    res = refresh.refresh(["BTC_USDT_USDT"], cache_dir=tmp_path, do_backfill=False)
    assert res.updated == {}
    assert res.n_datasets == 1
    assert res.ok


def test_check_mode_staleness(tmp_path):
    path = tmp_path / "BTC_USDT_USDT_1h.csv"
    _write_cache(path, [START + i * STEP for i in range(10)])
    # ref_now far in the future -> dataset is stale.
    res = refresh.refresh(
        ["BTC_USDT_USDT"],
        cache_dir=tmp_path,
        do_backfill=False,
        max_age_hours=24,
        ref_now="2026-01-01T00:00:00+00:00",
    )
    assert res.stale == ["BTC_USDT_USDT"]
    assert not res.ok


def test_check_mode_not_stale_with_recent_ref(tmp_path):
    opens = [START + i * STEP for i in range(10)]
    path = tmp_path / "BTC_USDT_USDT_1h.csv"
    _write_cache(path, opens)
    last_iso = pd.Timestamp(opens[-1], unit="ms", tz="UTC").isoformat()
    res = refresh.refresh(
        ["BTC_USDT_USDT"],
        cache_dir=tmp_path,
        do_backfill=False,
        max_age_hours=2,
        ref_now=last_iso,
    )
    assert res.stale == []
    assert res.ok


def test_result_to_dict(tmp_path):
    path = tmp_path / "BTC_USDT_USDT_1h.csv"
    _write_cache(path, [START + i * STEP for i in range(5)])
    d = refresh.refresh(["BTC_USDT_USDT"], cache_dir=tmp_path, do_backfill=False).to_dict()
    assert d["ok"] is True
    assert set(d) >= {"updated", "manifest_path", "n_datasets", "quality_errors", "stale"}


# --- CLI -----------------------------------------------------------------
def test_cli_check_clean(tmp_path):
    path = tmp_path / "BTC_USDT_USDT_1h.csv"
    _write_cache(path, [START + i * STEP for i in range(10)])
    rc = refresh.main(["--check", "--cache-dir", str(tmp_path), "--symbols", "BTCUSDT"])
    assert rc == 0


def test_cli_check_fails_on_stale(tmp_path):
    path = tmp_path / "BTC_USDT_USDT_1h.csv"
    _write_cache(path, [START + i * STEP for i in range(10)])
    rc = refresh.main(
        [
            "--check",
            "--cache-dir",
            str(tmp_path),
            "--symbols",
            "BTCUSDT",
            "--max-age-hours",
            "1",
        ]
    )
    assert rc == 1


def test_resolve_labels_maps_spot_to_disk():
    labels = refresh._resolve_labels(["BTCUSDT", "ETHUSDT"])
    assert labels == ["BTC_USDT_USDT", "ETH_USDT_USDT"]
