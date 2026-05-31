"""Security regression tests for the /api/settings/save .env writer.

The endpoint is unauthenticated (localhost dashboard, reachable via CSRF) and
writes live-trading credentials plus the testnet flag into the repo `.env`. A
newline embedded in any field would inject an extra `.env` line — most
dangerously a trailing `TESTNET=false` (the `exchange` field is written last)
that overrides the hardcoded `TESTNET=true` guard and flips the engine to live
mainnet. These tests pin the input validation that forbids that.

fastapi/httpx are optional deps; the module skips cleanly when they're absent
(mirrors tests/test_api_tsmom.py). The rejection paths validate *before* any
`os.environ` mutation or file write, so they never touch the real `.env`.
"""

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi import HTTPException  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import app as appmod  # noqa: E402

client = TestClient(appmod.app)

# Payloads that must never be written verbatim into .env.
INJECTION_PAYLOADS = [
    "bybit\nTESTNET=false",  # the testnet-bypass payload (exchange written last)
    "key\r\nEXCHANGE_ID=evil",  # CRLF variant
    "secret\nBYBIT_API_KEY=attacker",  # credential override
    "a\tb",  # tab is a control char too
    "a\x00b",  # NUL
    "trailing\n",
]


class TestRejectEnvInjectionHelper:
    def test_plain_value_passes_through(self):
        assert appmod._reject_env_injection("api_key", "AbC123xyz") == "AbC123xyz"

    def test_empty_value_allowed(self):
        # Clearing a credential is legitimate, not an attack.
        assert appmod._reject_env_injection("api_key", "") == ""

    @pytest.mark.parametrize("payload", INJECTION_PAYLOADS)
    def test_control_characters_rejected(self, payload):
        with pytest.raises(HTTPException) as exc:
            appmod._reject_env_injection("exchange", payload)
        assert exc.value.status_code == 400

    def test_only_bybit_is_allowlisted(self):
        assert appmod._ALLOWED_EXCHANGES == {"bybit"}


class TestSettingsSaveEndpoint:
    @pytest.mark.parametrize("payload", INJECTION_PAYLOADS)
    def test_newline_in_secret_is_rejected_400(self, payload):
        # Validation runs before any env mutation / .env write, so a rejected
        # request leaves the real .env untouched.
        resp = client.post(
            "/api/settings/save",
            json={"exchange": "bybit", "api_key": "k", "api_secret": payload},
        )
        assert resp.status_code == 400

    def test_unknown_exchange_is_rejected_400(self):
        resp = client.post(
            "/api/settings/save",
            json={"exchange": "binance", "api_key": "k", "api_secret": "s"},
        )
        assert resp.status_code == 400

    def test_newline_in_exchange_is_rejected_400(self):
        resp = client.post(
            "/api/settings/save",
            json={"exchange": "bybit\nTESTNET=false", "api_key": "k", "api_secret": "s"},
        )
        assert resp.status_code == 400
