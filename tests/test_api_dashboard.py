"""
API tests for the dashboard-upgrade endpoints (app.py):
  /api/signals, /signals, /api/tsmom/attribution, /api/tsmom/drawdowns,
  /api/tsmom/benchmark, the benchmark addition to /api/tsmom/backtest, and
  /api/trades/export.

Like test_api_tsmom.py these depend on the cached real OHLCV (data/cache/*_1h.csv,
gitignored, reproducible via data/download_binance.py) and SKIP cleanly when the
cache is absent. fastapi/httpx are optional; the module skips if they're missing.
"""
import csv
import io
import os

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

import app as appmod  # noqa: E402

CACHE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "data", "cache")
HAVE_CACHE = all(
    os.path.exists(os.path.join(CACHE, f"{s}_1h.csv"))
    for s in ("BTC_USDT_USDT", "ETH_USDT_USDT", "SOL_USDT_USDT")
)
needs_cache = pytest.mark.skipif(not HAVE_CACHE,
                                 reason="real OHLCV cache not present")

client = TestClient(appmod.app)


# ── Live signals ────────────────────────────────────────────────────────────────

def test_signals_page_served():
    r = client.get("/signals")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]
    assert "Live Signals" in r.text


@needs_cache
def test_api_signals_three_majors_with_strength():
    r = client.get("/api/signals")
    assert r.status_code == 200
    body = r.json()
    assert body["config"]["lookback"] == 720
    assert body["asof"]
    syms = {s["symbol"] for s in body["signals"]}
    assert syms == {"BTC/USDT", "ETH/USDT", "SOL/USDT"}
    for s in body["signals"]:
        assert s["side"] in ("LONG", "SHORT", "FLAT")
        assert 0.0 <= s["strength"] <= 100.0
        assert abs(s["target"]) <= 1.0 + 1e-9          # leverage cap 1.0
        assert -1.0 <= s["direction"] <= 1.0


def test_api_signals_404_when_cache_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(appmod, "TSMOM_CACHE", str(tmp_path))
    r = client.get("/api/signals")
    assert r.status_code == 404
    assert "download_binance" in r.json()["detail"]


# ── Attribution ─────────────────────────────────────────────────────────────────

@needs_cache
def test_api_attribution_breakdowns_and_shares():
    r = client.get("/api/tsmom/attribution?funding_bps=1")
    assert r.status_code == 200
    body = r.json()
    for key in ("by_asset", "by_direction", "by_year", "by_regime"):
        assert body[key], f"{key} should be non-empty"
        shares = sum(row["pct_of_total"] for row in body[key])
        assert shares == pytest.approx(1.0, abs=1e-2), f"{key} shares={shares}"
    # Friendly asset labels, all three majors present.
    assert {r["bucket"] for r in body["by_asset"]} == {"BTC/USDT", "ETH/USDT", "SOL/USDT"}
    # Direction split is long/short only.
    assert {r["bucket"] for r in body["by_direction"]} <= {"long", "short"}
    # Regime split is trending/choppy only.
    assert {r["bucket"] for r in body["by_regime"]} <= {"trending", "choppy"}


def test_api_attribution_404_when_cache_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(appmod, "TSMOM_CACHE", str(tmp_path))
    assert client.get("/api/tsmom/attribution").status_code == 404


# ── Drawdowns ───────────────────────────────────────────────────────────────────

@needs_cache
def test_api_drawdowns_ordered_and_shaped():
    r = client.get("/api/tsmom/drawdowns?top=5")
    assert r.status_code == 200
    body = r.json()
    assert body["count"] == len(body["drawdowns"]) <= 5
    depths = [d["depth"] for d in body["drawdowns"]]
    assert depths == sorted(depths)          # deepest (most negative) first
    for d in body["drawdowns"]:
        assert d["depth"] <= 0.0
        assert d["start"] and d["trough"]
        assert "ongoing" in d
        # A recovered period has a recovery date and a total duration.
        if not d["ongoing"]:
            assert d["recovery"] is not None
            assert d["duration_days"] is not None


# ── Benchmark ───────────────────────────────────────────────────────────────────

@needs_cache
def test_api_benchmark_stats_and_two_curves():
    r = client.get("/api/tsmom/benchmark?initial_equity=10000")
    assert r.status_code == 200
    body = r.json()
    s = body["stats"]
    for k in ("alpha_ann", "beta", "information_ratio", "correlation",
              "up_capture", "down_capture", "n_obs"):
        assert k in s
    assert body["benchmark_label"] == "Buy & Hold BTC"
    se, be = body["strategy_equity"], body["benchmark_equity"]
    assert 2 <= len(se) <= 320
    assert len(se) == len(be)                 # aligned, same downsample grid
    assert se[0]["v"] == pytest.approx(10000.0, rel=1e-6)
    assert be[0]["v"] == pytest.approx(10000.0, rel=1e-6)  # both rebased to start


@needs_cache
def test_backtest_now_includes_benchmark_line():
    # Regression: the benchmark addition must not break the existing payload.
    r = client.get("/api/tsmom/backtest?initial_equity=10000")
    assert r.status_code == 200
    body = r.json()
    assert body["metrics"]["n_assets"] == 3          # existing contract intact
    assert body["equity"][0]["v"] == pytest.approx(10000.0, rel=1e-6)
    bench = body["benchmark"]
    assert bench["label"] == "Buy & Hold BTC"
    assert "beta" in bench["stats"]
    assert len(bench["equity"]) == len(body["equity"])


# ── CSV export ──────────────────────────────────────────────────────────────────

@needs_cache
def test_export_tsmom_trades_csv():
    r = client.get("/api/trades/export?source=tsmom")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/csv")
    assert "attachment" in r.headers["content-disposition"]
    assert "tsmom_trades.csv" in r.headers["content-disposition"]
    rows = list(csv.DictReader(io.StringIO(r.text)))
    assert rows, "expected at least one exported trade"
    assert set(rows[0]) == {"symbol", "side", "entry_time", "exit_time",
                            "entry_price", "exit_price", "bars_held",
                            "avg_target", "return_pct"}
    assert rows[0]["side"] in ("LONG", "SHORT")
    assert rows[0]["symbol"] in ("BTC/USDT", "ETH/USDT", "SOL/USDT")


def test_export_live_trades_header_only_when_idle():
    # No live engine running → a valid header-only CSV, no cache needed.
    r = client.get("/api/trades/export?source=live")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/csv")
    header = r.text.splitlines()[0]
    assert header.split(",")[0] == "type"
    assert "net_pnl" in header


def test_export_bad_source_rejected():
    r = client.get("/api/trades/export?source=bogus")
    assert r.status_code == 400
