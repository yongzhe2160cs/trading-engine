"""Input-validation regression tests for the /api/backtest & /api/optimize models.

These endpoints are unauthenticated (localhost dashboard) and feed user numbers
straight into the backtest engine. Several were previously unconstrained, so a
degenerate value reached an unguarded division deep in ``backtest/engine.py``:

  * ``atr_multiplier`` → ``atr_sl_mult``; ``atr_tp_mult / atr_sl_mult`` is a
    ``0/0`` ZeroDivisionError when it is 0.
  * ``initial_capital`` of 0 divides by a zero peak-equity in the drawdown check.

The pydantic ``Field``/validator constraints turn those into a clean 422 at
request-parse time — *before* any data load or engine run — instead of an opaque
500. These tests pin that behaviour.

fastapi/httpx are optional deps; skip cleanly when absent (mirrors
tests/test_app_settings_security.py).
"""

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

import app as appmod  # noqa: E402

client = TestClient(appmod.app)


# --------------------------------------------------------------------------- #
# Model-level validation (no I/O — rejection happens before the engine runs)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "field,value",
    [
        ("atr_multiplier", 0),  # → 0/0 in atr_tp_mult / atr_sl_mult
        ("atr_multiplier", -1),
        ("initial_capital", 0),  # → div by zero peak-equity
        ("initial_capital", -100),
        ("risk_pc", 0),
        ("risk_pc", 1.5),  # > 100% risk per trade
        ("ema_fast", 0),
        ("ema_slow", 0),
        ("rsi_oversold", 150),  # outside 0..100
    ],
)
def test_backtest_rejects_degenerate_numbers(field, value):
    resp = client.post("/api/backtest", json={field: value})
    assert resp.status_code == 422, (field, value, resp.status_code)


@pytest.mark.parametrize(
    "payload",
    [
        {"ema_fast": 50, "ema_slow": 20},  # fast must be < slow
        {"rsi_oversold": 70, "rsi_overbought": 30},  # os must be < ob
    ],
)
def test_backtest_rejects_inverted_ordering(payload):
    resp = client.post("/api/backtest", json=payload)
    assert resp.status_code == 422, (payload, resp.status_code)


def test_optimize_rejects_zero_atr_mult():
    resp = client.post("/api/optimize", json={"atr_mult_range": [0.0, 1.5]})
    assert resp.status_code == 422, resp.status_code


def test_optimize_rejects_empty_range():
    resp = client.post("/api/optimize", json={"ema_fast_range": []})
    assert resp.status_code == 422, resp.status_code


def test_backtest_model_accepts_sane_defaults():
    """The validators must not reject the documented default parameters."""
    req = appmod.BacktestRequest()
    assert req.atr_multiplier > 0 and req.initial_capital > 0
    assert req.ema_fast < req.ema_slow
    assert req.rsi_oversold < req.rsi_overbought
