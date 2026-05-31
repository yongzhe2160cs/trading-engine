import pytest

import data.download_funding as funding


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    monkeypatch.setattr(funding.time, "sleep", lambda _: None)


def test_download_symbol_writes_valid_rates(tmp_path, monkeypatch):
    monkeypatch.setattr(funding, "CACHE", tmp_path)
    monkeypatch.setattr(funding, "_fetch", lambda inst_id, after: [] if after else [
        {"fundingTime": "200", "realizedRate": "0.0001"}])
    assert funding.download_symbol("BTC") == 1
    assert (tmp_path / "BTC_USDT_funding.csv").read_text().splitlines() == [
        "timestamp,funding_rate",
        "200,0.0001",
    ]


def test_download_symbol_rejects_stalled_cursor(tmp_path, monkeypatch):
    monkeypatch.setattr(funding, "CACHE", tmp_path)
    monkeypatch.setattr(funding, "_fetch", lambda *args: [
        {"fundingTime": "200", "fundingRate": "0.0001"}])
    with pytest.raises(ValueError, match="did not advance"):
        funding.download_symbol("BTC", pages=2)


def test_download_symbol_rejects_invalid_rate(tmp_path, monkeypatch):
    monkeypatch.setattr(funding, "CACHE", tmp_path)
    monkeypatch.setattr(funding, "_fetch", lambda *args: [
        {"fundingTime": "200", "fundingRate": "nan"}])
    with pytest.raises(ValueError, match="funding rate"):
        funding.download_symbol("BTC")


@pytest.mark.parametrize(
    ("kwargs", "label"),
    [
        ({"base": "btc/usdt"}, "base"),
        ({"base": "BTC", "pages": 0}, "pages"),
        ({"base": "BTC", "pages": 1001}, "pages"),
        ({"base": "BTC", "pages": True}, "pages"),
        ({"base": "BTC", "pause": float("inf")}, "pause"),
        ({"base": "BTC", "pause": -1}, "pause"),
    ],
)
def test_download_symbol_rejects_invalid_controls(kwargs, label):
    with pytest.raises(ValueError, match=label):
        funding.download_symbol(**kwargs)
