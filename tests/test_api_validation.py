"""Dashboard request validation regression tests."""
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

import app as appmod  # noqa: E402


client = TestClient(appmod.app)
ADMIN_HEADERS = {"X-Admin-Token": "test-token"}


@pytest.fixture(autouse=True)
def _admin_token(monkeypatch):
    monkeypatch.setenv("DASHBOARD_ADMIN_TOKEN", "test-token")


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/api/backtest", {"initial_capital": -1}),
        ("/api/backtest", {"timeframe": "1s"}),
        ("/api/backtest", {"ema_fast": 50, "ema_slow": 20}),
        ("/api/backtest", {"rsi_oversold": 80, "rsi_overbought": 20}),
        ("/api/backtest", {"start_date": "2026-01-01", "end_date": "2025-01-01"}),
        ("/api/optimize", {"ema_fast_range": list(range(100))}),
        ("/api/optimize", {"atr_mult_range": [-1]}),
    ],
)
def test_dashboard_rejects_invalid_workloads_before_execution(path, body, monkeypatch):
    monkeypatch.setattr(appmod, "fetch_ohlcv",
                        lambda *args, **kwargs: pytest.fail("fetch should not run"))
    assert client.post(path, json=body, headers=ADMIN_HEADERS).status_code == 422


def test_optimizer_uses_submitted_bounded_grid(monkeypatch):
    idx = appmod.pd.date_range("2025-01-01", periods=200, freq="1h", tz="UTC")
    frame = appmod.pd.DataFrame({"close": range(200)}, index=idx)
    captured = {}

    def fake_grid(df, symbol, param_grid):
        captured.update(param_grid)
        raise appmod.HTTPException(status_code=418, detail="stop after grid capture")

    monkeypatch.setattr(appmod, "fetch_ohlcv", lambda *args, **kwargs: frame)
    monkeypatch.setattr(appmod, "grid_search", fake_grid)
    body = {
        "start_date": "2025-01-01", "end_date": "2025-01-09",
        "ema_fast_range": [12], "ema_slow_range": [34],
        "atr_mult_range": [1.25], "rsi_low_range": [25], "rsi_high_range": [75],
    }
    assert client.post("/api/optimize", json=body, headers=ADMIN_HEADERS).status_code == 418
    assert captured == {
        "ema_fast": [12], "ema_slow": [34], "atr_sl_mult": [1.25],
        "atr_tp_mult": [1.875], "rsi_os": [25], "rsi_ob": [75],
    }
