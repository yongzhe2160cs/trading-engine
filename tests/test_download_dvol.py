import pytest

import data.download_dvol as dvol


NOW_MS = 2_000_000_000_000
START_MS = NOW_MS - 3_600_000


@pytest.fixture(autouse=True)
def _fixed_time(monkeypatch):
    monkeypatch.setattr(dvol.time, "time", lambda: NOW_MS / 1000)
    monkeypatch.setattr(dvol.time, "sleep", lambda _: None)


def test_download_writes_valid_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(dvol, "_fetch", lambda *args: [[START_MS, 60, 62, 59, 61]])
    assert dvol.download("BTC", "1h", START_MS, tmp_path) == 1
    assert (tmp_path / "BTC_dvol_1h.csv").read_text().splitlines() == [
        "timestamp,dvol_open,dvol_high,dvol_low,dvol_close",
        f"{START_MS},60.0,62.0,59.0,61.0",
    ]


def test_download_allows_empty_response(tmp_path, monkeypatch):
    monkeypatch.setattr(dvol, "_fetch", lambda *args: [])
    assert dvol.download("BTC", "1h", START_MS, tmp_path) == 0


def test_download_rejects_invalid_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(dvol, "_fetch", lambda *args: [[START_MS, 60, 58, 59, 61]])
    with pytest.raises(ValueError, match="invalid candle"):
        dvol.download("BTC", "1h", START_MS, tmp_path)


@pytest.mark.parametrize(
    ("currency", "interval", "start_ms", "label"),
    [
        ("btc", "1h", START_MS, "currency"),
        ("BTC", "2h", START_MS, "interval"),
        ("BTC", "1h", True, "start_ms"),
        ("BTC", "1h", NOW_MS, "before"),
    ],
)
def test_download_rejects_invalid_controls(tmp_path, currency, interval, start_ms, label):
    with pytest.raises(ValueError, match=label):
        dvol.download(currency, interval, start_ms, tmp_path)
