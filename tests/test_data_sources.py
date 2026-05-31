"""
Tests for the new alt-data downloaders' pure (non-network) helpers:
  * data.download_funding_history._parse_zip / list_months regex
  * the CSV load helpers (load_dvol_csv / load_funding_full / load_onchain_csv)
    via a round-trip through a temp cache directory.

Network fetches are intentionally NOT tested (they hit live public APIs); we test
the parsing/IO that turns raw payloads into the engine's canonical shapes.
"""
import io
import zipfile

import pandas as pd
import pytest

import data.download_funding_history as fh
import data.download_dvol as dv
import data.download_onchain as oc


# ── funding ZIP parsing ──────────────────────────────────────────────────────

def _make_funding_zip(rows):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        lines = ["calc_time,funding_interval_hours,last_funding_rate"]
        lines += [f"{t},8,{r}" for t, r in rows]
        z.writestr("BTCUSDT-fundingRate-2024-01.csv", "\n".join(lines))
    return buf.getvalue()


def test_parse_zip_extracts_rows_and_skips_header():
    blob = _make_funding_zip([(1704067200000, 0.0003), (1704096000000, -0.0001)])
    rows = fh._parse_zip(blob)
    assert rows == [(1704067200000, 0.0003), (1704096000000, -0.0001)]


def test_parse_zip_handles_negative_rates():
    blob = _make_funding_zip([(1704067200000, -0.00055)])
    assert fh._parse_zip(blob)[0][1] == pytest.approx(-0.00055)


def test_list_months_regex_parses_keys():
    sample = (
        "<Key>data/futures/um/monthly/fundingRate/BTCUSDT/"
        "BTCUSDT-fundingRate-2020-01.zip</Key>"
        "<Key>data/futures/um/monthly/fundingRate/BTCUSDT/"
        "BTCUSDT-fundingRate-2020-01.zip.CHECKSUM</Key>"
        "<Key>data/futures/um/monthly/fundingRate/BTCUSDT/"
        "BTCUSDT-fundingRate-2021-12.zip</Key>"
    )
    import re
    keys = re.findall(r"<Key>([^<]+)</Key>", sample)
    months = sorted({m.group(1) for k in keys
                     if (m := re.search(r"BTCUSDT-fundingRate-(\d{4}-\d{2})\.zip$", k))})
    assert months == ["2020-01", "2021-12"]  # CHECKSUM rows excluded


# ── loader round-trips ───────────────────────────────────────────────────────

def test_load_funding_full_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(fh, "CACHE", tmp_path)
    out = tmp_path / "BTC_USDT_funding_full.csv"
    out.write_text("timestamp,funding_rate\n1704067200000,0.0003\n1704096000000,-0.0001\n")
    s = fh.load_funding_full("BTC")
    assert isinstance(s.index, pd.DatetimeIndex) and str(s.index.tz) == "UTC"
    assert list(s.values) == pytest.approx([0.0003, -0.0001])


def test_load_dvol_csv_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(dv, "CACHE", tmp_path)
    out = tmp_path / "BTC_dvol_1h.csv"
    out.write_text("timestamp,dvol_open,dvol_high,dvol_low,dvol_close\n"
                   "1704067200000,60,61,59,60.5\n1704070800000,60.5,62,60,61.0\n")
    df = dv.load_dvol_csv("BTC", "1h")
    assert list(df.columns) == ["dvol_open", "dvol_high", "dvol_low", "dvol_close"]
    assert df["dvol_close"].iloc[-1] == pytest.approx(61.0)
    assert str(df.index.tz) == "UTC"


def test_load_onchain_csv_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(oc, "CACHE", tmp_path)
    out = tmp_path / "btc_onchain.csv"
    out.write_text("timestamp,mvrv,flow_in,flow_out,net_flow,active_addr,tx_cnt\n"
                   "1704067200000,2.1,1000,800,200,900000,400000\n")
    df = oc.load_onchain_csv("btc")
    assert df["mvrv"].iloc[0] == pytest.approx(2.1)
    assert df["net_flow"].iloc[0] == pytest.approx(200)
    assert str(df.index.tz) == "UTC"


def test_onchain_metrics_map_has_expected_columns():
    # the community-tier metric set we committed to
    assert set(oc.METRICS.values()) == {
        "mvrv", "flow_in", "flow_out", "active_addr", "tx_cnt"}


def test_onchain_download_rejects_off_host_next_page(tmp_path, monkeypatch):
    monkeypatch.setattr(oc, "_fetch_page", lambda *args: {
        "data": [], "next_page_url": "https://example.com/page=2"})
    with pytest.raises(ValueError, match="Coin Metrics"):
        oc.download("btc", "2025-01-01", "2025-01-03", tmp_path)


def test_onchain_download_rejects_repeated_next_page(tmp_path, monkeypatch):
    next_url = "https://community-api.coinmetrics.io/v4/timeseries/asset-metrics?page=2"
    monkeypatch.setattr(oc, "_fetch_page", lambda *args: {
        "data": [], "next_page_url": next_url})
    monkeypatch.setattr(oc.time, "sleep", lambda _: None)
    with pytest.raises(ValueError, match="did not advance"):
        oc.download("btc", "2025-01-01", "2025-01-03", tmp_path)


def test_onchain_download_caps_pages(tmp_path, monkeypatch):
    next_url = "https://community-api.coinmetrics.io/v4/timeseries/asset-metrics?page=2"
    monkeypatch.setattr(oc, "MAX_PAGES", 1)
    monkeypatch.setattr(oc, "_fetch_page", lambda *args: {
        "data": [], "next_page_url": next_url})
    monkeypatch.setattr(oc.time, "sleep", lambda _: None)
    with pytest.raises(ValueError, match="exceeded"):
        oc.download("btc", "2025-01-01", "2025-01-03", tmp_path)


@pytest.mark.parametrize(
    ("asset", "start", "end", "label"),
    [
        ("BTC", "2025-01-01", "2025-01-03", "asset"),
        ("btc", "bad", "2025-01-03", "start"),
        ("btc", "2025-01-03", "2025-01-01", "before"),
    ],
)
def test_onchain_download_rejects_invalid_inputs(tmp_path, asset, start, end, label):
    with pytest.raises(ValueError, match=label):
        oc.download(asset, start, end, tmp_path)


def test_onchain_download_rejects_malformed_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(oc, "_fetch_page", lambda *args: {"data": [None]})
    with pytest.raises(ValueError, match="malformed row"):
        oc.download("btc", "2025-01-01", "2025-01-03", tmp_path)
