"""download_binance.download() writes the cache atomically (no network)."""

from __future__ import annotations

import csv

import pytest

from data import download_binance


def _page(start_ms, n, step):
    # Binance kline: [openTime, o, h, l, c, v, closeTime, ...]; download() keeps
    # the first 6 columns.
    return [
        [start_ms + i * step, "1", "2", "0.5", "1.5", "10", start_ms + (i + 1) * step]
        for i in range(n)
    ]


def test_download_writes_expected_csv(tmp_path, monkeypatch):
    step = download_binance._INTERVAL_MS["1h"]
    start = 1_600_000_000_000

    calls = {"n": 0}

    def fake_fetch(symbol, interval, cursor):
        calls["n"] += 1
        return _page(start, 3, step) if calls["n"] == 1 else []

    monkeypatch.setattr(download_binance, "_fetch_page", fake_fetch)
    # Freeze "now" well past the data so the loop terminates on the short page.
    monkeypatch.setattr(download_binance.time, "time", lambda: (start + 100 * step) / 1000)

    out = download_binance.download("BTCUSDT", "1h", start, tmp_path)
    assert out == tmp_path / "BTC_USDT_USDT_1h.csv"

    rows = list(csv.reader(out.open()))
    assert rows[0] == ["timestamp", "open", "high", "low", "close", "volume"]
    assert len(rows) == 4  # header + 3 bars
    assert rows[1][0] == str(start)


def test_download_is_atomic_no_temp_left(tmp_path, monkeypatch):
    step = download_binance._INTERVAL_MS["1h"]
    start = 1_600_000_000_000

    def fake_fetch(symbol, interval, cursor):
        return _page(start, 2, step) if cursor == start else []

    monkeypatch.setattr(download_binance, "_fetch_page", fake_fetch)
    monkeypatch.setattr(download_binance.time, "time", lambda: (start + 100 * step) / 1000)

    download_binance.download("ETHUSDT", "1h", start, tmp_path)
    # Only the final CSV should remain — no .tmp scratch files.
    names = sorted(p.name for p in tmp_path.iterdir())
    assert names == ["ETH_USDT_USDT_1h.csv"]


def test_download_overwrite_preserves_on_rewrite(tmp_path, monkeypatch):
    step = download_binance._INTERVAL_MS["1h"]
    start = 1_600_000_000_000
    monkeypatch.setattr(download_binance.time, "time", lambda: (start + 100 * step) / 1000)
    monkeypatch.setattr(
        download_binance,
        "_fetch_page",
        lambda s, i, c: _page(start, 2, step) if c == start else [],
    )
    out = download_binance.download("SOLUSDT", "1h", start, tmp_path)
    first = out.read_text()
    # Re-download writes the same content via os.replace; file stays valid.
    download_binance.download("SOLUSDT", "1h", start, tmp_path)
    assert out.read_text() == first


def test_module_has_no_csv_import():
    # The csv module is no longer used directly here (atomic_write_csv handles it).
    import data.download_binance as m

    assert not hasattr(m, "csv")


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-q"]))
