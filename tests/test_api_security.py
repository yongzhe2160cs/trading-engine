"""Dashboard admin-gate and .env persistence regression tests."""
import asyncio

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

import app as appmod  # noqa: E402


client = TestClient(appmod.app)


def test_sensitive_controls_disabled_without_admin_token(monkeypatch):
    monkeypatch.delenv("DASHBOARD_ADMIN_TOKEN", raising=False)
    assert client.post("/api/forward/start", json={}).status_code == 503
    assert client.post("/api/forward/stop").status_code == 503
    assert client.post("/api/settings/save", json={}).status_code == 503
    assert client.get("/api/forward/status").status_code == 503
    assert client.post("/api/backtest", json={}).status_code == 503
    assert client.post("/api/optimize", json={}).status_code == 503
    assert client.get("/api/tsmom/backtest").status_code == 503
    assert client.get("/api/tsmom/gate").status_code == 503


def test_sensitive_controls_reject_wrong_admin_token(monkeypatch):
    monkeypatch.setenv("DASHBOARD_ADMIN_TOKEN", "correct-token")
    r = client.post("/api/forward/start", json={}, headers={"X-Admin-Token": "wrong-token"})
    assert r.status_code == 403


def test_env_update_preserves_unrelated_settings(tmp_path):
    path = tmp_path / ".env"
    path.write_text("# alerts\nTELEGRAM_CHAT_ID=abc\nBYBIT_API_KEY=old\n", encoding="utf-8")
    appmod._update_env_file(str(path), {"BYBIT_API_KEY": "new", "TESTNET": "true"})
    text = path.read_text(encoding="utf-8")
    assert "TELEGRAM_CHAT_ID=abc" in text
    assert "BYBIT_API_KEY=new" in text
    assert "TESTNET=true" in text


def test_env_update_rejects_newline_injection(tmp_path):
    with pytest.raises(ValueError, match="newlines"):
        appmod._update_env_file(str(tmp_path / ".env"), {"BYBIT_API_KEY": "bad\nKEY=oops"})


def test_env_update_quotes_values_that_dotenv_could_reinterpret(tmp_path):
    path = tmp_path / ".env"
    appmod._update_env_file(str(path), {"BYBIT_API_KEY": " key#with$chars "})
    assert path.read_text(encoding="utf-8") == "BYBIT_API_KEY=' key#with$chars '\n"


def test_env_update_rejects_invalid_key(tmp_path):
    with pytest.raises(ValueError, match="Invalid environment key"):
        appmod._update_env_file(str(tmp_path / ".env"), {"GOOD\nINJECTED": "value"})


def test_env_update_preserves_original_when_replace_fails(tmp_path, monkeypatch):
    path = tmp_path / ".env"
    path.write_text("BYBIT_API_KEY=old\n", encoding="utf-8")
    monkeypatch.setattr(appmod.os, "replace",
                        lambda src, dst: (_ for _ in ()).throw(OSError("disk error")))
    with pytest.raises(OSError, match="disk error"):
        appmod._update_env_file(str(path), {"BYBIT_API_KEY": "new"})
    assert path.read_text(encoding="utf-8") == "BYBIT_API_KEY=old\n"
    assert not (tmp_path / ".env.tmp").exists()


def test_forward_adapter_remains_stopping_when_worker_join_times_out():
    class Trader:
        def request_stop(self):
            pass

    class Thread:
        def join(self, timeout):
            pass

        def is_alive(self):
            return True

    adapter = appmod.SharedLiveWebTrader.__new__(appmod.SharedLiveWebTrader)
    adapter.trader = Trader()
    adapter._thread = Thread()
    adapter.status = "RUNNING"
    assert asyncio.run(adapter.stop()) is False
    assert adapter.status == "STOPPING"


def test_forward_adapter_marks_unrealized_pnl_unavailable_without_mark_price():
    position = type("Position", (), {
        "side": "long", "entry": 100.0, "size": 2.0, "sl": 90.0, "tp": 120.0,
        "entry_time": None,
    })()
    risk = type("Risk", (), {"equity": 10_000.0, "open_positions": {"BTC/USDT:USDT": position}})()
    adapter = appmod.SharedLiveWebTrader.__new__(appmod.SharedLiveWebTrader)
    adapter.symbol = "BTC/USDT:USDT"
    adapter.timeframe = "1h"
    adapter.initial_capital = 10_000.0
    adapter.status = "RUNNING"
    adapter.trader = type("Trader", (), {
        "risk": risk, "pending_entries": {},
    })()
    status = adapter.get_status()
    assert status["position"]["unrealized_pnl_usd"] is None
    assert status["position"]["unrealized_pnl_pc"] is None


def test_stop_endpoint_reserves_stopping_state_before_await(monkeypatch):
    class Engine:
        status = "RUNNING"

        async def stop(self):
            assert self.status == "STOPPING"
            return False

    monkeypatch.setattr(appmod, "live_engine", Engine())
    with pytest.raises(appmod.HTTPException) as exc:
        asyncio.run(appmod.api_stop_forward(None))
    assert exc.value.status_code == 409


def test_start_endpoint_preserves_active_conflict(monkeypatch):
    engine = type("Engine", (), {"status": "STOPPING"})()
    monkeypatch.setattr(appmod, "live_engine", engine)
    with pytest.raises(appmod.HTTPException) as exc:
        appmod.api_start_forward(appmod.ForwardStartRequest(), None)
    assert exc.value.status_code == 400
