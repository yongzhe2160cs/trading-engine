"""
API tests for the TSMOM dashboard endpoints (app.py).

These hit the FastAPI app via TestClient. They depend on the cached real OHLCV
(`data/cache/*_1h.csv`, gitignored, reproducible via data/download_binance.py),
so they SKIP cleanly when the cache is absent (e.g. fresh CI checkout) rather
than failing. fastapi/httpx are optional deps; the whole module skips if missing.
"""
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
ADMIN_HEADERS = {"X-Admin-Token": "test-token"}


@pytest.fixture(autouse=True)
def _admin_token(monkeypatch):
    monkeypatch.setenv("DASHBOARD_ADMIN_TOKEN", "test-token")


def test_paths_are_repo_relative_not_hardcoded():
    # Regression: the merged app.py hardcoded /Users/.../agy/trading paths.
    assert appmod.PROJECT_ROOT.endswith("trader")
    assert appmod.static_path.startswith(appmod.PROJECT_ROOT)
    assert "agy/trading" not in appmod.static_path


def test_symbols_endpoint_still_works():
    r = client.get("/api/symbols")
    assert r.status_code == 200
    assert "BTC/USDT" in r.json()["symbols"]


@needs_cache
def test_tsmom_signal_returns_three_legs():
    r = client.get("/api/tsmom/signal?equity=10000")
    assert r.status_code == 200
    body = r.json()
    assert body["config"]["lookback"] == 720
    assert body["config"]["rebalance"] == 24
    assert body["capital_per_leg"] == pytest.approx(10000 / 3, rel=1e-3)
    assert len(body["legs"]) == 3
    for leg in body["legs"]:
        assert leg["side"] in ("LONG", "SHORT", "FLAT")
        assert abs(leg["target"]) <= 1.0 + 1e-9  # lev cap 1.0
        # notional sign matches the side
        if leg["side"] == "LONG":
            assert leg["notional"] > 0
        elif leg["side"] == "SHORT":
            assert leg["notional"] < 0


@needs_cache
def test_tsmom_signal_equity_scales_notional():
    a = client.get("/api/tsmom/signal?equity=10000").json()
    b = client.get("/api/tsmom/signal?equity=20000").json()
    # Same targets, double equity → double notional per leg.
    for la, lb in zip(a["legs"], b["legs"]):
        assert lb["notional"] == pytest.approx(2 * la["notional"], rel=1e-6)


@needs_cache
def test_tsmom_gate_passes_on_real_data():
    r = client.get("/api/tsmom/gate?n_boot=500", headers=ADMIN_HEADERS)
    assert r.status_code == 200
    body = r.json()
    assert body["passed"] is True
    assert body["book_return_level"]["passes"] is True
    assert body["book_return_level"]["hac_p"] < 0.05
    assert body["sol_fold"]["verdict"] == "PASS"


@needs_cache
def test_tsmom_backtest_returns_metrics_and_curve():
    r = client.get("/api/tsmom/backtest?initial_equity=10000", headers=ADMIN_HEADERS)
    assert r.status_code == 200
    body = r.json()
    m = body["metrics"]
    assert m["n_assets"] == 3
    assert -1.0 < m["max_drawdown"] <= 0.0
    assert m["sharpe"] > 0  # the deployable book is profitable net of costs
    # Downsampled equity curve: capped, ordered, starts at the initial equity.
    eq = body["equity"]
    assert 2 <= len(eq) <= 320
    assert eq[0]["v"] == pytest.approx(10000.0, rel=1e-6)
    assert eq[-1]["v"] > 0


def test_tsmom_signal_404_when_cache_missing(tmp_path, monkeypatch):
    # Point the endpoint at an empty dir → graceful 404, not a 500.
    monkeypatch.setattr(appmod, "TSMOM_CACHE", str(tmp_path))
    r = client.get("/api/tsmom/signal")
    assert r.status_code == 404
    assert "download_binance" in r.json()["detail"]


@pytest.mark.parametrize(
    ("path", "headers"),
    [
        ("/api/tsmom/signal", {}),
        ("/api/tsmom/backtest", ADMIN_HEADERS),
        ("/api/tsmom/gate", ADMIN_HEADERS),
    ],
)
def test_tsmom_endpoints_reject_partial_major_cache(path, headers, monkeypatch):
    monkeypatch.setattr(appmod, "load_multiple_csv", lambda *args: {"BTC_USDT_USDT": object()})
    r = client.get(path, headers=headers)
    assert r.status_code == 404
    assert "ETH_USDT_USDT" in r.json()["detail"]
    assert "SOL_USDT_USDT" in r.json()["detail"]


@pytest.mark.parametrize(
    "path",
    [
        "/api/tsmom/signal?equity=-1",
        "/api/tsmom/signal?lookback=0",
        "/api/tsmom/backtest?funding_bps=-1",
        "/api/tsmom/gate?folds=0",
        "/api/tsmom/gate?n_boot=999999999",
    ],
)
def test_tsmom_endpoints_reject_invalid_or_unbounded_inputs(path):
    headers = ADMIN_HEADERS if path.startswith(("/api/tsmom/backtest", "/api/tsmom/gate")) else {}
    assert client.get(path, headers=headers).status_code == 422
