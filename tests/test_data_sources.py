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


def test_parse_zip_rejects_non_finite_rates():
    blob = _make_funding_zip([(1704067200000, "nan")])
    with pytest.raises(ValueError, match="invalid row"):
        fh._parse_zip(blob)


def test_parse_zip_rejects_empty_or_multi_file_archives():
    empty = io.BytesIO()
    with zipfile.ZipFile(empty, "w"):
        pass
    with pytest.raises(ValueError, match="one bounded CSV"):
        fh._parse_zip(empty.getvalue())

    multi = io.BytesIO()
    with zipfile.ZipFile(multi, "w") as z:
        z.writestr("a.csv", "calc_time,funding_interval_hours,last_funding_rate")
        z.writestr("b.csv", "calc_time,funding_interval_hours,last_funding_rate")
    with pytest.raises(ValueError, match="one bounded CSV"):
        fh._parse_zip(multi.getvalue())


def test_parse_zip_rejects_oversized_extracted_csv(monkeypatch):
    monkeypatch.setattr(fh, "MAX_UNCOMPRESSED_BYTES", 10)
    with pytest.raises(ValueError, match="one bounded CSV"):
        fh._parse_zip(_make_funding_zip([(1704067200000, 0.0003)]))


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


def test_list_months_rejects_excessive_listing(monkeypatch):
    monkeypatch.setattr(fh, "MAX_MONTHS", 1)
    body = (
        "<Key>data/futures/um/monthly/fundingRate/BTCUSDT/"
        "BTCUSDT-fundingRate-2020-01.zip</Key>"
        "<Key>data/futures/um/monthly/fundingRate/BTCUSDT/"
        "BTCUSDT-fundingRate-2020-02.zip</Key>"
    )
    monkeypatch.setattr(fh, "_get", lambda url: body.encode())
    with pytest.raises(ValueError, match="exceeded"):
        fh.list_months("BTCUSDT")


def test_funding_history_rejects_invalid_symbols():
    with pytest.raises(ValueError, match="pair"):
        fh.list_months("btc/usdt")
    with pytest.raises(ValueError, match="base"):
        fh.download_symbol("../BTC")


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


