"""A requested response the server never confirms is logged, not silent."""
import json
import logging
import time

import pytest

from realtime_api.realtime_client import RealtimeClient
from realtime_api.voice_session import VoiceSession


class Ws:
    def __init__(self):
        self.sent = []

    def send(self, data):
        self.sent.append(json.loads(data))


def make(speak_only=True):
    client = RealtimeClient("ws://test", "token")
    client._ws = Ws()
    voice = VoiceSession(client, speak_only=speak_only)
    voice.create_timeout_s = 0.05
    client._dispatch({"type": "session.updated"})
    return client, voice


def warnings(caplog):
    return [r.getMessage() for r in caplog.records
            if r.name == "realtime_api.voice_session" and r.levelno >= logging.WARNING]


def test_unconfirmed_say_warns_once_and_changes_nothing(caplog):
    client, voice = make()
    voice.say("hello")
    voice.say("later")
    time.sleep(0.3)
    assert len(warnings(caplog)) == 1 and "sentence of 5 characters" in warnings(caplog)[0]
    assert voice.response_active and list(voice._say_queue) == ["later"]
    assert sum(e["type"] == "response.create" for e in client._ws.sent) == 1


@pytest.mark.parametrize("speak_only,response", [(True, {"id": "r", "metadata": {"source": "say"}}),
                                                 (False, {"id": "r"})])
def test_confirmed_say_does_not_warn(caplog, speak_only, response):
    caplog.set_level(logging.DEBUG)
    client, voice = make(speak_only)
    voice.say("hello")
    client._dispatch({"type": "response.created", "response": response})
    time.sleep(0.2)
    assert not warnings(caplog)
    assert any("sending response.create" in r.getMessage() for r in caplog.records)


def test_unrequested_response_does_not_count_as_confirmation(caplog):
    client, voice = make()
    voice.say("hello")
    client._dispatch({"type": "response.created", "response": {"id": "auto"}})
    time.sleep(0.3)
    assert len(warnings(caplog)) == 1


def test_unconfirmed_answer_warns(caplog):
    _client, voice = make()
    voice.answer("answer them")
    time.sleep(0.3)
    assert "answer to the person" in warnings(caplog)[0]


def test_connection_closed_while_unconfirmed_warns_once(caplog):
    client, voice = make()
    voice.say("hello")
    client._dispatch({"type": "connection.closed"})
    time.sleep(0.3)
    assert len(warnings(caplog)) == 1 and "connection closed" in warnings(caplog)[0]


def test_a_late_old_timer_leaves_the_newer_create_watched(caplog):
    client, voice = make()
    voice.create_timeout_s = 30.0          # nothing fires by itself in this test
    voice._watch_create("sentence A")
    old = voice._create_timer
    voice._watch_create("sentence B")     # replaces A; A's cancel comes too late, its callback runs anyway
    new = voice._create_timer
    old.function()
    assert voice._create_timer is new and not warnings(caplog)
    new.function()                          # B's own time runs out: the warning names B, once
    assert len(warnings(caplog)) == 1 and "sentence B" in warnings(caplog)[0]
    new.function()
    assert len(warnings(caplog)) == 1
    new.cancel()


def test_the_watch_waits_five_seconds_by_default_in_a_daemon_timer():
    client = RealtimeClient("ws://test", "token")
    client._ws = Ws()
    voice = VoiceSession(client, speak_only=True)
    assert voice.create_timeout_s == 5.0  # long enough for a slow server, short enough to see in the ride
    client._dispatch({"type": "session.updated"})
    voice.say("hello")
    timer = voice._create_timer
    try:
        assert timer is not None and timer.daemon  # a pending watch never keeps the agent from exiting
    finally:
        timer.cancel()
