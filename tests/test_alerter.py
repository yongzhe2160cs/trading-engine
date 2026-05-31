"""
Tests for live/alerter.py.

The HTTP transport and the clock are injected, so these tests never touch the
network or the wall clock. SQLite + the log fallback write to pytest tmp paths.
"""

import json


import live.alerter as alerter_mod
from live.alerter import Alerter, DD_THRESHOLDS, HISTORY_LIMIT, get_alerter


class RecordingPost:
    """Stand-in for the urllib POST. Records calls; configurable status/raise."""

    def __init__(self, status=200, raise_exc=None):
        self.status = status
        self.raise_exc = raise_exc
        self.calls = []  # list of (url, body:str, headers:dict)

    def __call__(self, url, data, headers):
        self.calls.append((url, data.decode(), dict(headers)))
        if self.raise_exc is not None:
            raise self.raise_exc
        return self.status


class FakeClock:
    def __init__(self, t=0.0):
        self.t = t

    def __call__(self):
        return self.t

    def advance(self, secs):
        self.t += secs


def make_alerter(tmp_path, **kw):
    defaults = dict(
        log_file=tmp_path / "alerts.log",
        db_path=tmp_path / "alerts.db",
        throttle_sec=3600,
        clock=FakeClock(),
    )
    defaults.update(kw)
    return Alerter(**defaults)


# ── transports ─────────────────────────────────────────────────────────────────


def test_webhook_post_payload_and_url(tmp_path):
    post = RecordingPost()
    a = make_alerter(tmp_path, webhook_url="https://hooks.example.com/x", http_post=post)
    sent = a.send("signal", "Title here", "Body here", level="info")
    assert sent is True
    assert len(post.calls) == 1
    url, body, headers = post.calls[0]
    assert url == "https://hooks.example.com/x"
    assert headers["Content-Type"] == "application/json"
    payload = json.loads(body)
    # Slack uses `text`, Discord uses `content` — both present for compatibility.
    assert "Title here" in payload["text"]
    assert "Body here" in payload["text"]
    assert payload["text"] == payload["content"]
    assert payload["type"] == "signal"
    assert payload["level"] == "info"
    # No fallback log written when delivery succeeds.
    assert not (tmp_path / "alerts.log").exists()


def test_ntfy_post_url_and_headers(tmp_path):
    post = RecordingPost()
    a = make_alerter(tmp_path, ntfy_topic="my-topic", ntfy_server="https://ntfy.sh", http_post=post)
    a.send("drawdown", "DD breached", "Current 11%", level="critical")
    url, body, headers = post.calls[0]
    assert url == "https://ntfy.sh/my-topic"
    assert body == "Current 11%"
    assert headers["Title"] == "DD breached"
    assert headers["Priority"] == "5"  # critical
    assert headers["Tags"] == "rotating_light"


def test_ntfy_server_trailing_slash_stripped(tmp_path):
    post = RecordingPost()
    a = make_alerter(tmp_path, ntfy_topic="t", ntfy_server="https://ntfy.sh/", http_post=post)
    a.send("signal", "T", "M")
    assert post.calls[0][0] == "https://ntfy.sh/t"


def test_both_webhook_and_ntfy_fire(tmp_path):
    post = RecordingPost()
    a = make_alerter(tmp_path, webhook_url="https://hook", ntfy_topic="t", http_post=post)
    a.send("signal", "T", "M")
    urls = {c[0] for c in post.calls}
    assert urls == {"https://hook", "https://ntfy.sh/t"}


def test_log_fallback_when_no_transport(tmp_path):
    a = make_alerter(tmp_path)  # neither webhook nor ntfy
    a.send("signal", "Title", "Message", level="warning")
    logf = tmp_path / "alerts.log"
    assert logf.exists()
    content = logf.read_text()
    assert "WARNING" in content
    assert "signal" in content
    assert "Title" in content


def test_log_fallback_when_transport_fails(tmp_path):
    post = RecordingPost(raise_exc=RuntimeError("boom"))
    a = make_alerter(tmp_path, webhook_url="https://hook", http_post=post)
    a.send("signal", "Title", "Message")
    # Delivery raised → still logged, nothing lost.
    assert (tmp_path / "alerts.log").exists()


def test_non_2xx_status_triggers_fallback(tmp_path):
    post = RecordingPost(status=500)
    a = make_alerter(tmp_path, webhook_url="https://hook", http_post=post)
    a.send("signal", "Title", "Message")
    assert (tmp_path / "alerts.log").exists()


# ── throttling ───────────────────────────────────────────────────────────────


def test_throttle_suppresses_same_key(tmp_path):
    post = RecordingPost()
    clock = FakeClock()
    a = make_alerter(tmp_path, webhook_url="https://hook", http_post=post, clock=clock)
    assert a.send("signal", "A") is True
    assert a.send("signal", "B") is False  # within window → throttled
    assert len(post.calls) == 1


def test_throttle_releases_after_window(tmp_path):
    post = RecordingPost()
    clock = FakeClock()
    a = make_alerter(
        tmp_path, webhook_url="https://hook", http_post=post, throttle_sec=3600, clock=clock
    )
    assert a.send("signal", "A") is True
    clock.advance(3601)
    assert a.send("signal", "B") is True
    assert len(post.calls) == 2


def test_distinct_dedup_keys_not_throttled(tmp_path):
    post = RecordingPost()
    a = make_alerter(tmp_path, webhook_url="https://hook", http_post=post)
    assert a.send("signal", "A", dedup_key="k1") is True
    assert a.send("signal", "B", dedup_key="k2") is True
    assert len(post.calls) == 2


def test_throttle_false_bypasses(tmp_path):
    post = RecordingPost()
    a = make_alerter(tmp_path, webhook_url="https://hook", http_post=post)
    assert a.send("x", "A", dedup_key="same", throttle=False) is True
    assert a.send("x", "B", dedup_key="same", throttle=False) is True
    assert len(post.calls) == 2


# ── drawdown latch logic ───────────────────────────────────────────────────────


def test_drawdown_fires_each_threshold_once(tmp_path):
    a = make_alerter(tmp_path, webhook_url="https://hook", http_post=RecordingPost())
    assert a.alert_drawdown(0.07) == [0.05]
    assert a.alert_drawdown(0.08) == []  # still in 5% band, already fired
    assert a.alert_drawdown(0.12) == [0.10]
    assert a.alert_drawdown(0.16) == [0.15]
    assert a.alert_drawdown(0.20) == []  # all latched


def test_drawdown_single_call_fires_all_crossed(tmp_path):
    a = make_alerter(tmp_path, webhook_url="https://hook", http_post=RecordingPost())
    assert a.alert_drawdown(0.16) == list(DD_THRESHOLDS)


def test_drawdown_recovery_rearms(tmp_path):
    a = make_alerter(tmp_path, webhook_url="https://hook", http_post=RecordingPost())
    assert a.alert_drawdown(0.11) == [0.05, 0.10]
    assert a.alert_drawdown(0.02) == []  # recovered below 5% → re-arm
    assert a.alert_drawdown(0.06) == [0.05]  # fires again


def test_drawdown_below_first_threshold_silent(tmp_path):
    a = make_alerter(tmp_path)
    assert a.alert_drawdown(0.03) == []
    assert not (tmp_path / "alerts.log").exists()


# ── gate status transitions ────────────────────────────────────────────────────


def test_gate_status_baseline_then_transitions(tmp_path):
    a = make_alerter(tmp_path, webhook_url="https://hook", http_post=RecordingPost())
    assert a.alert_gate_status(True) is False  # first call = baseline, silent
    assert a.alert_gate_status(True) is False  # no change
    assert a.alert_gate_status(False) is True  # PASS → FAIL fires
    assert a.alert_gate_status(False) is False
    assert a.alert_gate_status(True) is True  # FAIL → PASS fires


# ── daily summary self-gating ──────────────────────────────────────────────────


def test_maybe_daily_summary_once_per_day(tmp_path):
    from datetime import datetime, timezone

    a = make_alerter(tmp_path, webhook_url="https://hook", http_post=RecordingPost())
    d1a = datetime(2026, 5, 30, 0, 5, tzinfo=timezone.utc)
    d1b = datetime(2026, 5, 30, 12, 0, tzinfo=timezone.utc)
    d2 = datetime(2026, 5, 31, 0, 1, tzinfo=timezone.utc)
    assert a.maybe_daily_summary(d1a, 0, 0, 10000) is False  # baseline, no emit
    assert a.maybe_daily_summary(d1b, 0, 0, 10000) is False  # same day
    assert a.maybe_daily_summary(d2, 50, 0.005, 10050) is True  # new day → emit
    assert a.maybe_daily_summary(d2, 50, 0.005, 10050) is False


# ── semantic helper levels ─────────────────────────────────────────────────────


def test_position_closed_level_by_pnl(tmp_path):
    a = make_alerter(tmp_path)
    a.alert_position_closed("BTC/USDT", "long", 50.0, 0.02, "tp")
    a.alert_position_closed("ETH/USDT", "long", -30.0, -0.01, "sl")
    hist = a.get_history()
    by_sym = {h["data"]["symbol"]: h for h in hist}
    assert by_sym["BTC/USDT"]["level"] == "success"
    assert by_sym["ETH/USDT"]["level"] == "warning"


def test_signal_helper_payload(tmp_path):
    a = make_alerter(tmp_path)
    a.alert_signal("SOL/USDT", "long", 0.82)
    h = a.get_history()[0]
    assert h["type"] == "signal"
    assert h["data"] == {"asset": "SOL/USDT", "direction": "long", "strength": 0.82}


# ── history persistence ─────────────────────────────────────────────────────────


def test_history_newest_first_and_capped(tmp_path):
    a = make_alerter(tmp_path)
    for i in range(HISTORY_LIMIT + 5):
        # distinct dedup keys so throttling never suppresses
        a.send("signal", f"alert {i}", dedup_key=f"k{i}")
    hist = a.get_history(limit=HISTORY_LIMIT + 50)
    assert len(hist) == HISTORY_LIMIT  # trimmed to last 100
    assert hist[0]["title"] == f"alert {HISTORY_LIMIT + 4}"  # newest first
    # the very first alerts were evicted
    titles = {h["title"] for h in hist}
    assert "alert 0" not in titles


def test_history_round_trips_data(tmp_path):
    a = make_alerter(tmp_path)
    a.send("position_open", "T", "M", data={"symbol": "BTC/USDT", "size": 0.1})
    h = a.get_history()[0]
    assert h["data"]["symbol"] == "BTC/USDT"
    assert h["data"]["size"] == 0.1


def test_throttled_alert_not_persisted(tmp_path):
    a = make_alerter(tmp_path)
    a.send("signal", "first")
    a.send("signal", "second")  # throttled
    hist = a.get_history()
    assert len(hist) == 1
    assert hist[0]["title"] == "first"


# ── default transport / clock ────────────────────────────────────────────────


def test_default_http_post_uses_urlopen(tmp_path, monkeypatch):
    # _default_http_post (the real urllib path) returns the HTTP status code.
    captured = {}

    class _Resp:
        status = 204

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout=None):
        captured["url"] = req.full_url
        captured["data"] = req.data
        return _Resp()

    monkeypatch.setattr(alerter_mod, "urlopen", fake_urlopen)
    status = alerter_mod._default_http_post(
        "https://hook.example/x", b"payload", {"Content-Type": "application/json"}
    )
    assert status == 204
    assert captured["url"] == "https://hook.example/x"
    assert captured["data"] == b"payload"


def test_default_clock_is_callable(tmp_path):
    # Constructing without an injected clock wires the wall clock (time.time).
    a = Alerter(db_path=tmp_path / "a.db", log_file=tmp_path / "a.log")
    assert callable(a._clock)
    assert isinstance(a._clock(), float)


# ── DB / persistence robustness ──────────────────────────────────────────────


def _break(a, monkeypatch):
    def boom(*args, **kw):
        raise RuntimeError("db down")

    monkeypatch.setattr(a, "_connect", boom)


def test_init_db_failure_is_swallowed(tmp_path, monkeypatch):
    a = make_alerter(tmp_path)
    _break(a, monkeypatch)
    a._init_db()  # must not raise


def test_persist_failure_is_swallowed(tmp_path, monkeypatch):
    a = make_alerter(tmp_path)
    _break(a, monkeypatch)
    assert a.send("signal", "x") is True  # send succeeds; persist swallowed


def test_history_read_failure_returns_empty(tmp_path, monkeypatch):
    a = make_alerter(tmp_path)
    a.send("signal", "x")
    _break(a, monkeypatch)
    assert a.get_history() == []


def test_history_handles_corrupt_data_json(tmp_path):
    a = make_alerter(tmp_path)
    a.send("signal", "x", dedup_key="k")
    # Corrupt the stored JSON blob directly.
    with a._connect() as conn:
        conn.execute("UPDATE alerts SET data = 'not-json'")
        conn.commit()
    h = a.get_history()[0]
    assert h["data"] == {}  # undecodable → empty dict, not a crash


# ── transport failure branches ───────────────────────────────────────────────


def test_ntfy_send_failure_falls_back(tmp_path):
    post = RecordingPost(raise_exc=RuntimeError("ntfy down"))
    a = make_alerter(tmp_path, ntfy_topic="t", http_post=post)
    assert a.send("signal", "x") is True  # delivery failed → logged, still ok
    assert (tmp_path / "alerts.log").exists()


def test_log_fallback_failure_is_swallowed(tmp_path, monkeypatch):
    a = make_alerter(tmp_path)  # no transport → always falls back to the log
    blocker = tmp_path / "blocker"
    blocker.write_text("file")
    a.log_file = blocker / "nested" / "alerts.log"  # parent is a file → mkdir fails
    assert a.send("signal", "x") is True  # log fallback error swallowed


# ── semantic helpers ─────────────────────────────────────────────────────────


def test_alert_position_opened_payload(tmp_path):
    a = make_alerter(tmp_path)
    a.alert_position_opened("BTC/USDT:USDT", "long", 0.5, 100.0, 90.0, 130.0)
    h = a.get_history()[0]
    assert h["type"] == "position_open"
    assert "R:R 3.00" in h["message"]  # (130-100)/(100-90) = 3.0


def test_alert_funding_breakeven_payload(tmp_path):
    a = make_alerter(tmp_path)
    a.alert_funding_breakeven(1.5, 1.0, 0.5)
    h = a.get_history()[0]
    assert h["type"] == "funding_breakeven"
    assert h["level"] == "warning"
    assert h["data"]["overshoot"] == 0.5


# ── module singleton ─────────────────────────────────────────────────────────


def test_get_alerter_builds_once_and_caches(monkeypatch):
    built = []

    class _Fake:
        def __init__(self, **kw):
            built.append(kw)

    monkeypatch.setattr(alerter_mod, "Alerter", _Fake)
    monkeypatch.setattr(alerter_mod, "_alerter", None)
    a = get_alerter()
    b = get_alerter()
    assert a is b and len(built) == 1
