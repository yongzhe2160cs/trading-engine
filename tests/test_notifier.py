"""Notifier failures must never escape into trading control flow."""
import json

import utils.notifier as notifier


def test_notify_reads_current_environment(monkeypatch):
    sent = {}

    class Response:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    def fake_urlopen(req, timeout):
        sent["url"] = req.full_url
        sent["body"] = json.loads(req.data)
        return Response()

    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "new-token")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "new-chat")
    monkeypatch.setattr(notifier, "urlopen", fake_urlopen)
    notifier.notify("price < limit", blocking=True)
    assert "new-token" in sent["url"]
    assert sent["body"]["chat_id"] == "new-chat"
    assert "price &lt; limit" in sent["body"]["text"]


def test_notify_contains_thread_start_failure(monkeypatch):
    class Thread:
        def __init__(self, *args, **kwargs):
            pass

        def start(self):
            raise RuntimeError("no threads")

    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "token")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "chat")
    monkeypatch.setattr(notifier.threading, "Thread", Thread)
    notifier.notify("critical state", level="critical")
