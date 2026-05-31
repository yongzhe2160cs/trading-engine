import asyncio

import pandas as pd
import pytest

pytest.importorskip("ccxt")
from core import live_engine as live_engine_module  # noqa: E402
from core.live_engine import LiveTradingEngine, _positive_float  # noqa: E402


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf"), True, None])
def test_positive_float_rejects_invalid_values(value):
    with pytest.raises(ValueError, match="positive finite"):
        _positive_float(value, "value")


def test_engine_rejects_invalid_initial_capital():
    with pytest.raises(ValueError, match="initial_capital"):
        LiveTradingEngine(initial_capital=float("nan"))


def test_warmup_retries_inside_existing_coroutine(monkeypatch):
    frame = pd.DataFrame(
        {
            "open": [1.0] * 300,
            "high": [1.0] * 300,
            "low": [1.0] * 300,
            "close": [1.0] * 300,
            "volume": [1.0] * 300,
        },
        index=pd.date_range("2025-01-01", periods=300, freq="min"),
    )

    class DataManager:
        def __init__(self):
            self.live_calls = 0

        def fetch_live_ohlcv(self, symbol, timeframe, limit):
            self.live_calls += 1
            return None if self.live_calls == 1 else frame

        def fetch_ticker(self, symbol):
            return None

    manager = DataManager()
    monkeypatch.setattr(live_engine_module, "DataManager", lambda: manager)
    engine = LiveTradingEngine()
    engine.status = "RUNNING"
    sleeps = []

    async def fake_sleep(seconds):
        sleeps.append(seconds)
        if seconds == 2:
            engine.status = "IDLE"

    monkeypatch.setattr(live_engine_module.asyncio, "sleep", fake_sleep)
    asyncio.run(engine._main_loop())

    assert manager.live_calls == 2
    assert sleeps == [10, 2]
    assert engine._run_task is None
