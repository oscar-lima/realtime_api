"""--reword-confirm: a small model rewords an order into one question that names the action (fake model only here).

The recorded case of 2026-11-13: "You are holding the red apple inserted into the box" was read back as a doubt about a
fact; the fixed rules can only say "I heard: ... Shall I do that?". The model may say "Shall I insert the red apple into
the box?". On a timeout, an error, NONE or an unusable answer the fixed rules ask as before; the planner always gets the
person's own words after the yes.
"""

import json
import os
import shutil
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from realtime_api import confirm_reword
from test_voice_agent import make_agent, rva, talk  # noqa: F401 - rva is a fixture

DATA = os.path.join(os.path.dirname(__file__), "data", "confirm_reword_orders.json")
ORDERS = json.load(open(DATA))["orders"]
RECORDED = "You are holding the red apple inserted into the box"


class FakeModel:
    """Answers from a table; counts calls; may wait or fail."""

    def __init__(self, answers=None, delay_s=0.0, error=None):
        self.answers = answers or {}
        self.delay_s, self.error = delay_s, error
        self.calls = []

    def __call__(self, messages):
        self.calls.append(messages)
        if self.delay_s:
            time.sleep(self.delay_s)
        if self.error:
            raise self.error
        return self.answers.get(messages[-1]["content"], "NONE")


def reword_agent(rva, model, timeout_s=1.5, natural_confirm=True):
    agent = make_agent(rva)
    agent.args.natural_confirm = natural_confirm
    agent.logged = []
    agent._ask_n = 0
    agent._reworder = confirm_reword.Reworder(model, timeout_s, log=agent.logged.append)
    agent._spawn = lambda work: work()   # the question comes at once in the test, in its own thread live
    return agent


def test_parse_answer_takes_one_short_question_only():
    assert confirm_reword.parse_answer("Shall I pick the relay?") == "Shall I pick the relay?"
    assert confirm_reword.parse_answer('  "Shall I pick the relay?"\n') == "Shall I pick the relay?"
    assert confirm_reword.parse_answer("NONE") == "" and confirm_reword.parse_answer("None.") == ""
    assert confirm_reword.parse_answer("") == "" and confirm_reword.parse_answer(None) == ""
    assert confirm_reword.parse_answer("Shall I pick the relay?\nShall I place it?") == ""
    assert confirm_reword.parse_answer("Shall I pick the relay.") == ""                     # not a question
    assert confirm_reword.parse_answer("Do you want the relay?") == ""                       # English: Shall I only
    assert confirm_reword.parse_answer("Shall I " + "pick " * 30 + "it?") == ""             # too long
    assert confirm_reword.parse_answer("Soll ich das Relais greifen?", "de") == "Soll ich das Relais greifen?"
    assert confirm_reword.parse_answer("¿Cojo la fresa?", "es") == "¿Cojo la fresa?"


def test_the_recorded_sentence_is_asked_as_the_action_and_the_planner_gets_the_persons_words(rva):
    model = FakeModel({RECORDED: "Shall I insert the red apple into the box?"})
    agent = reword_agent(rva, model)
    assert talk(agent, RECORDED) == [("say", "Shall I insert the red apple into the box?")]
    assert talk(agent, "yes") == [("pass", RECORDED), ("say", "Okay.")]
    assert len(model.calls) == 1
    assert model.calls[0][-1] == {"role": "user", "content": RECORDED}
    assert "English" in model.calls[0][0]["content"]


def test_without_the_flag_no_model_is_asked_and_the_fixed_rules_say_what_they_heard(rva):
    agent = make_agent(rva)
    agent.args.natural_confirm = True
    assert talk(agent, RECORDED) == [("say", f"I heard: {RECORDED}. Shall I do that?")]


@pytest.mark.parametrize("model", [FakeModel(), FakeModel({RECORDED: "Sure, I can do that."}),
                                   FakeModel(error=ConnectionError("proxy down"))],
                         ids=["none", "not-a-question", "error"])
def test_none_an_unusable_answer_or_an_error_fall_back_to_the_fixed_rules(rva, model):
    agent = reword_agent(rva, model)
    assert talk(agent, RECORDED) == [("say", f"I heard: {RECORDED}. Shall I do that?")]
    assert talk(agent, "Pick the relay") == [("say", "Shall I pick the relay?")]   # step 1 rules as before
    assert agent._pending == "Pick the relay"


def test_a_slow_model_is_not_waited_for_longer_than_the_timeout(rva):
    model = FakeModel({RECORDED: "Shall I insert the red apple into the box?"}, delay_s=0.6)
    agent = reword_agent(rva, model, timeout_s=0.2)
    started = time.monotonic()
    said = talk(agent, RECORDED)
    assert time.monotonic() - started < 0.5
    assert said == [("say", f"I heard: {RECORDED}. Shall I do that?")]
    assert any("no answer within 0.2 s" in line for line in agent.logged)


def test_asked_again_the_same_question_comes_without_a_second_model_call(rva):
    model = FakeModel({RECORDED: "Shall I insert the red apple into the box?"})
    agent = reword_agent(rva, model)
    talk(agent, RECORDED)
    spawned = []
    agent._spawn = spawned.append
    said = talk(agent, "soup")   # a stray word while the yes is due: asked again, at once, from the first answer
    assert said == [("say", "Shall I insert the red apple into the box?")] and spawned == []
    assert len(model.calls) == 1


def test_the_reworder_asks_the_model_once_per_order_and_language_also_after_none():
    model = FakeModel({"pick the relay": "Shall I pick the relay?"})
    reworder = confirm_reword.Reworder(model)
    assert reworder.cached("pick the relay", "en") is None
    for _ in range(2):
        assert reworder.question("pick the relay", "en", "English") == "Shall I pick the relay?"
        assert reworder.question("going for lunch", "en", "English") == ""
    assert len(model.calls) == 2 and reworder.cached("going for lunch", "en") == ""


def test_a_question_that_comes_after_the_order_changed_is_not_said(rva):
    agent = reword_agent(rva, FakeModel({RECORDED: "Shall I insert the red apple into the box?"}))
    pending = []
    agent._spawn = pending.append   # the model answers later
    assert talk(agent, RECORDED) == []
    assert talk(agent, "no") == [("say", "Okay, I ignore it.")]
    agent.out = []
    pending[0]()
    assert agent.out == []


def test_other_languages_are_reworded_too_and_fall_back_to_the_read_back(rva):
    model = FakeModel({"coge la fresa": "¿Cojo la fresa?"})
    agent = reword_agent(rva, model)
    assert talk(agent, "coge la fresa") == [("say", "¿Cojo la fresa?")]
    assert "Spanish" in model.calls[0][0]["content"]
    agent._pending = ""
    assert talk(agent, "coge la manzana") == [("say", "¿Coge la manzana?")]   # NONE: the old read-back


def test_the_real_orders_test_set_holds_at_least_30_orders_with_sayable_answers():
    real = [entry for entry in ORDERS if entry["expected"]]
    assert len(real) >= 30 and len({entry["order"] for entry in ORDERS}) == len(ORDERS)
    for entry in ORDERS:
        expected = entry["expected"]
        if expected == "NONE":
            assert confirm_reword.parse_answer(expected) == ""
            continue
        assert confirm_reword.parse_answer(expected) == expected, entry["order"]
        for word in entry["must_contain"]:
            assert word in expected.lower(), (entry["order"], word)


def test_every_real_order_is_asked_as_the_model_words_it_or_by_the_fixed_rules(rva):
    model = FakeModel({entry["order"]: entry["expected"] for entry in ORDERS})
    for entry in ORDERS:
        agent = reword_agent(rva, model)
        agent._confirm(entry["order"])
        if agent._pending != entry["order"]:   # the fixed rules do not take it as an order: never asked
            continue
        question = agent.out[-1][1]
        if entry["expected"] == "NONE":
            assert question == (rva.natural_question(entry["order"]) or rva.heard_question(entry["order"]))
        else:
            assert question == entry["expected"]


def test_flag_and_model_options(rva, monkeypatch):
    for name in ("REALTIME_REWORD_CONFIRM", "REALTIME_REWORD_MODEL", "REALTIME_REWORD_TIMEOUT_S"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("sys.argv", ["realtime_voice_agent"])
    args = rva.parse_args()
    assert args.reword_confirm is False                     # off in code
    assert args.reword_model == confirm_reword.DEFAULT_MODEL and args.reword_timeout == 1.5
    monkeypatch.setenv("REALTIME_REWORD_CONFIRM", "1")
    monkeypatch.setenv("REALTIME_REWORD_TIMEOUT_S", "0.8")
    args = rva.parse_args()
    assert args.reword_confirm is True and args.reword_timeout == 0.8
    monkeypatch.setattr("sys.argv", ["realtime_voice_agent", "--reword-model", "glm-5.3-flash"])
    assert rva.parse_args().reword_model == "glm-5.3-flash"


def test_the_gui_option_maps_to_the_flag(tmp_path):
    package = tmp_path / "realtime_api"
    (package / "scripts").mkdir(parents=True)
    (package / ".venv" / "bin").mkdir(parents=True)
    shutil.copy(os.path.join(os.path.dirname(__file__), "..", "scripts", "run_voice_agent.sh"), package / "scripts")
    fake_python = package / ".venv" / "bin" / "python"
    fake_python.write_text('#!/bin/sh\nshift\necho "$@"\n')
    fake_python.chmod(0o755)
    env = dict(os.environ, ROSBRIDGE_URL="ws://localhost:9090", LITELLM_API_KEY="k")

    def args_for(*options):
        out = subprocess.run(["bash", str(package / "scripts" / "run_voice_agent.sh"), "voice_agent:=cedar", *options],
                             env=env, capture_output=True, text=True, timeout=20)
        return out.stdout.strip().splitlines()[-1]

    assert "--reword-confirm" in args_for("voice_reword_confirm:=true")
    assert "--reword-confirm" not in args_for("voice_reword_confirm:=false")
    assert "voice_reword_confirm" not in args_for("voice_reword_confirm:=false")


class _Proxy(BaseHTTPRequestHandler):
    seen = []

    def do_POST(self):  # noqa: N802 - http.server API
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Proxy.seen.append((self.path, self.headers["Authorization"], body))
        reply = json.dumps({"choices": [{"message": {"content": "Shall I pick the relay?"}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(reply)

    def log_message(self, *args):
        pass


def test_the_http_call_goes_to_the_proxys_chat_endpoint():
    server = HTTPServer(("127.0.0.1", 0), _Proxy)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = confirm_reword.chat_url(f"http://127.0.0.1:{server.server_port}")
        call = confirm_reword.http_chat(url, "secret", "gemini-3.5-flash-lite", 2.0)
        reworder = confirm_reword.Reworder(call)
        assert reworder.question("pick the relay", "en", "English") == "Shall I pick the relay?"
    finally:
        server.shutdown()
    path, auth, body = _Proxy.seen[-1]
    assert path == "/v1/chat/completions" and auth == "Bearer secret"
    assert body["model"] == "gemini-3.5-flash-lite" and body["messages"][-1]["content"] == "pick the relay"
    assert confirm_reword.chat_url("ws://host:4000/v1/") == "http://host:4000/v1/chat/completions"
