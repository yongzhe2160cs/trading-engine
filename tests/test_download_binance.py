import pytest

import data.download_binance as binance


NOW_MS = 2_000_000_000_000
START_MS = NOW_MS - 86_400_000


@pytest.fixture(autouse=True)
def _fixed_time(monkeypatch):
    monkeypatch.setattr(binance.time, "time", lambda: NOW_MS / 1000)
    monkeypatch.setattr(binance.time, "sleep", lambda _: None)


def _row(timestamp, high=2):
    return [timestamp, 1, high, 1, 1, 1]


def test_download_writes_valid_normalized_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(binance, "_fetch_page", lambda *args: [_row(START_MS)])
    out = binance.download("BTCUSDT", "1h", START_MS, tmp_path)
    assert out.name == "BTC_USDT_USDT_1h.csv"
    assert out.read_text().splitlines() == [
        "timestamp,open,high,low,close,volume",
        f"{START_MS},1.0,2.0,1.0,1.0,1.0",
    ]


def test_download_rejects_empty_response(tmp_path, monkeypatch):
    monkeypatch.setattr(binance, "_fetch_page", lambda *args: [])
    with pytest.raises(ValueError, match="No Binance candles"):
        binance.download("BTCUSDT", "1h", START_MS, tmp_path)


def test_download_rejects_invalid_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(binance, "_fetch_page", lambda *args: [_row(START_MS, high=0.5)])
    with pytest.raises(ValueError, match="invalid kline"):
        binance.download("BTCUSDT", "1h", START_MS, tmp_path)


def test_download_rejects_stalled_pagination(tmp_path, monkeypatch):
    step = binance._INTERVAL_MS["1h"]
    monkeypatch.setattr(binance, "_fetch_page", lambda *args: [_row(START_MS - step)])
    with pytest.raises(ValueError, match="did not advance"):
        binance.download("BTCUSDT", "1h", START_MS, tmp_path)


def test_download_caps_pages(tmp_path, monkeypatch):
    monkeypatch.setattr(binance, "MAX_PAGES", 1)
    monkeypatch.setattr(binance, "_fetch_page", lambda symbol, interval, cursor: [_row(cursor)] * 1000)
    with pytest.raises(ValueError, match="exceeded"):
        binance.download("BTCUSDT", "1h", START_MS, tmp_path)


@pytest.mark.parametrize(
    ("symbol", "interval", "start_ms", "label"),
    [
        ("btc/usdt", "1h", START_MS, "symbol"),
        ("BTCUSDT", "2h", START_MS, "interval"),
        ("BTCUSDT", "1h", True, "start_ms"),
        ("BTCUSDT", "1h", NOW_MS, "before"),
    ],
)
def test_download_rejects_invalid_inputs(tmp_path, symbol, interval, start_ms, label):
    with pytest.raises(ValueError, match=label):
        binance.download(symbol, interval, start_ms, tmp_path)
