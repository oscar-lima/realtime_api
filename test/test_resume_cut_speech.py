"""--resume-cut-speech: an explanation cut off by noise or side talk is said again; anything unknown drops the rest.

The session part runs against fakes (no audio hardware, no server); the verdict part is a plain state machine with an
injected clock; the agent part checks what it reports (a transcript thrown away, a stop, an order, the ids it passed on).
"""

import base64
import importlib.machinery
import importlib.util
import os
import shutil
import subprocess
import types

import numpy as np
import pytest

from realtime_api.cut_resume import DROPS, IRRELEVANT, PASSED, CutResume
from realtime_api.voice_session import VoiceSession
from test_realtime_client import FakeEngine, make_client

_AGENT = os.path.join(os.path.dirname(__file__), "..", "scripts", "realtime_voice_agent")
TEXT = "I will drive to table one. Then I perceive it closely. After that I pick the cup. Finally I bring it to you."
AUDIO = base64.b64encode(np.ones(10, dtype=np.int16).tobytes()).decode()


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


class FakeVoice:
    def __init__(self):
        self.released = []

    def release_cut(self, text):
        self.released.append(text)


def make_cuts(**kwargs):
    clock, voice, lines = Clock(), FakeVoice(), []
    cuts = CutResume(voice, clock=clock, log=lines.append, **kwargs)
    return cuts, voice, clock, lines


def cut(cuts, text=TEXT, played=2500, open_=True, cut_id=1):
    from realtime_api.cut_resume import CutInfo
    cuts.on_cut(CutInfo(cut_id, text, "loud voice", played, open_))


# ---------------------------------------------------------------- session: text, hold, queue

def make_session(on_cut=None, resume=True):
    client = make_client()
    client.session_ready.set()
    engine = FakeEngine()
    cuts = []
    session = VoiceSession(client, engine, speak_only=True, barge_in="any", resume_cut=resume,
                           on_cut=(lambda info: cuts.append(info)) if on_cut is None else on_cut)
    return client, engine, session, cuts


def start_say(client, session, text, resumable=True, response="r1", item="item_1", delta=True):
    session.say(text, resumable=resumable)
    client._dispatch({"type": "response.created", "response": {"id": response, "metadata": {"source": "say"}}})
    if delta:
        client._dispatch({"type": "response.output_audio.delta", "response_id": response, "item_id": item, "delta": AUDIO})


def requests(client):
    return [e["response"]["instructions"] for e in client._ws.sent if e["type"] == "response.create"]


def test_a_cut_of_a_spoken_sentence_reports_the_whole_original_text_and_holds_the_queue():
    client, engine, session, cuts = make_session()
    start_say(client, session, TEXT)
    session.say("Table one is clear.", resumable=True)  # queued behind it
    engine.playback.played["item_1"] = 5500
    assert session.interrupt("loud voice")
    assert len(cuts) == 1 and cuts[0].text == TEXT and cuts[0].played_ms == 5500 and cuts[0].reason == "loud voice"
    client._dispatch({"type": "response.done", "response": {"id": "r1", "output": []}})
    assert len(requests(client)) == 1  # the response ended, the queued sentence is held, not spoken over the interrupter
    session.release_cut(TEXT)
    assert TEXT in requests(client)[1]  # the whole text first ...
    client._dispatch({"type": "response.created", "response": {"id": "r2", "metadata": {"source": "say"}}})
    client._dispatch({"type": "response.done", "response": {"id": "r2", "output": []}})
    assert "Table one is clear." in requests(client)[2]  # ... then what was queued


def test_the_resume_text_is_the_whole_text_for_every_played_time_and_sentence_length():
    # sentences of 6 / 1 / 1 / 2 seconds: no position estimate, never a skipped word
    for played in (0, 300, 5500, 6200, 7100, 9990, 10000):
        client, engine, session, cuts = make_session()
        start_say(client, session, TEXT)
        engine.playback.played["item_1"] = played
        session.interrupt("loud voice")
        assert cuts[0].text == TEXT


def test_the_original_text_is_kept_when_the_spoken_language_differs_and_no_transcript_arrives():
    client, engine, session, cuts = make_session()
    session.language = "Spanish"  # the voice speaks a translation; the text of /speak stays the original
    start_say(client, session, TEXT)  # only audio deltas, no output transcript at all (mismatched chunks)
    session.interrupt("loud voice")
    assert cuts[0].text == TEXT


def test_a_sentence_of_the_agent_itself_and_a_stop_word_are_never_held():
    client, engine, session, cuts = make_session()
    start_say(client, session, "Pick the cup?", resumable=False)  # an own read-back
    session.interrupt("loud voice")
    assert cuts == [] and not session._cut_held()
    client, engine, session, cuts = make_session()
    start_say(client, session, TEXT)
    session.interrupt("stop word")  # the hard stop bypasses the hold
    assert cuts == [] and not session._cut_held()


def test_flag_off_changes_nothing():
    client, engine, session, cuts = make_session(resume=False)
    start_say(client, session, TEXT)
    session.interrupt("loud voice")
    assert cuts == [] and not session._cut_held()
    session.say("Next.")
    client._dispatch({"type": "response.done", "response": {"id": "r1", "output": []}})
    assert "Next." in requests(client)[-1]


def test_a_failing_cut_handler_never_leaves_the_queue_held():
    def boom(info):
        raise RuntimeError("x")
    client, engine, session, cuts = make_session(on_cut=boom)
    start_say(client, session, TEXT)
    session.interrupt("loud voice")
    assert not session._cut_held()


def test_a_hold_ends_by_itself_and_with_the_session():
    client, engine, session, cuts = make_session()
    start_say(client, session, TEXT)
    session.interrupt("loud voice")
    assert session._cut_held()
    session._cut_hold_until = 1.0  # long ago
    assert not session._cut_held()
    start_say(client, session, TEXT, response="r3", item="item_3")
    session.interrupt("loud voice")
    assert session._cut_held()
    client._dispatch({"type": "connection.closed"})
    assert not session._cut_held()


def test_a_stop_word_cuts_a_resumed_sentence_again_without_a_hold():
    client, engine, session, cuts = make_session()
    start_say(client, session, TEXT)
    session.interrupt("loud voice")
    session.release_cut(TEXT)
    client._dispatch({"type": "response.created", "response": {"id": "r2", "metadata": {"source": "say"}}})
    client._dispatch({"type": "response.output_audio.delta", "response_id": "r2", "item_id": "item_2", "delta": AUDIO})
    assert engine.playing and session.interrupt("stop word")
    assert not engine.playing and len(cuts) == 1 and not session._cut_held()


# ---------------------------------------------------------------- verdicts

def test_an_empty_or_filtered_transcript_resumes_the_whole_text():
    for outcome in (IRRELEVANT,):
        cuts, voice, clock, lines = make_cuts()
        cut(cuts)
        cuts.speech_stopped()
        cuts.transcript(outcome)
        assert voice.released == [TEXT]
    assert any("resume" in line for line in lines)


def test_a_stop_an_order_or_the_confirm_flow_drops_the_rest():
    cuts, voice, clock, lines = make_cuts()
    cut(cuts)
    cuts.speech_stopped()
    cuts.transcript(DROPS)
    assert voice.released == [None]


def test_no_transcript_means_unknown_and_drops():
    cuts, voice, clock, lines = make_cuts()
    cut(cuts, open_=False)
    clock.now += 3.9
    cuts.tick()
    assert voice.released == []
    clock.now += 0.2
    cuts.tick()
    assert voice.released == [None] and "unknown" in lines[-1]


def test_a_voice_that_is_still_open_is_waited_for_then_dropped_never_spoken_over():
    cuts, voice, clock, lines = make_cuts()
    cut(cuts)
    cuts.transcript(IRRELEVANT)  # the verdict is in, but the person is still talking
    assert voice.released == []
    clock.now += 9.0
    cuts.tick()
    assert voice.released == []
    clock.now += 1.5
    cuts.tick()
    assert voice.released == [None]
    cuts, voice, clock, lines = make_cuts()
    cut(cuts)
    cuts.transcript(IRRELEVANT)
    cuts.speech_stopped()  # it ends: the verdict now counts
    assert voice.released == [TEXT]


def test_passed_on_words_resume_only_with_a_heard_line_of_their_own_id_with_reply_and_forward_false():
    cuts, voice, clock, lines = make_cuts()
    cut(cuts, open_=False)
    cuts.transcript(PASSED, ["a-1"])
    cuts.heard("a-9", False, False)       # another id: ignored
    cuts.heard("", False, False)          # no id: ignored
    assert voice.released == []
    cuts.heard("a-1", False, False)
    assert voice.released == [TEXT]


@pytest.mark.parametrize("reply,forward,error", [(True, False, False), (False, True, False), (False, False, True)])
def test_a_reply_a_forward_or_an_error_of_the_runner_drops(reply, forward, error):
    cuts, voice, clock, lines = make_cuts()
    cut(cuts, open_=False)
    cuts.transcript(PASSED, ["a-1"])
    cuts.heard("a-1", reply, forward, error)
    assert voice.released == [None]


def test_a_missing_heard_line_drops_at_the_wait_bound():
    cuts, voice, clock, lines = make_cuts()
    cut(cuts, open_=False)
    cuts.transcript(PASSED, ["a-1"])
    clock.now += 7.9
    cuts.tick()
    assert voice.released == []
    clock.now += 0.2
    cuts.tick()
    assert voice.released == [None] and "no verdict" in lines[-1]


def test_a_heard_line_that_beats_the_transcript_is_still_used():
    cuts, voice, clock, lines = make_cuts()
    cut(cuts, open_=False)
    cuts.heard("a-1", False, False)  # the runner was faster than the agent's own bookkeeping
    assert voice.released == []
    cuts.transcript(PASSED, ["a-1"])
    assert voice.released == [TEXT]


def test_two_identical_utterances_have_two_ids_and_each_needs_its_own_verdict():
    cuts, voice, clock, lines = make_cuts()
    cut(cuts, open_=False)
    cuts.transcript(PASSED, ["a-1"])
    cuts.speech_started()
    cuts.speech_stopped()
    cuts.transcript(PASSED, ["a-2"])
    cuts.heard("a-1", False, False)
    assert voice.released == []
    cuts.heard("a-2", False, False)
    assert voice.released == [TEXT]


def test_every_utterance_begun_since_the_cut_needs_an_explicit_irrelevant_verdict():
    cuts, voice, clock, lines = make_cuts()
    cut(cuts, open_=False)
    cuts.speech_started()   # a second utterance begins before the first transcript
    cuts.speech_stopped()
    cuts.transcript(IRRELEVANT)
    assert voice.released == []
    cuts.transcript(IRRELEVANT)
    assert voice.released == [TEXT]
    cuts, voice, clock, lines = make_cuts()
    cut(cuts, open_=False)
    cuts.speech_started()
    cuts.speech_stopped()
    cuts.transcript(IRRELEVANT)
    cuts.transcript(DROPS)  # the second one is an order
    assert voice.released == [None]


def test_a_stale_verdict_of_an_older_cut_cannot_authorise_a_resume_of_a_new_one():
    cuts, voice, clock, lines = make_cuts()
    cut(cuts, open_=False)
    cuts.transcript(PASSED, ["a-1"])
    cuts.connection_lost()               # reconnect: unknown, drop, ids forgotten
    assert voice.released == [None]
    cut(cuts, open_=False, cut_id=2)     # a new cut with a new utterance passed on under a new id
    cuts.transcript(PASSED, ["b-1"])
    cuts.heard("a-1", False, False)      # the old irrelevant verdict arrives late, same text, old id
    assert voice.released == [None]
    cuts.heard("b-1", False, False)
    assert voice.released == [None, TEXT]


def test_a_new_cut_cancels_the_old_one_and_a_stale_cut_is_dropped():
    cuts, voice, clock, lines = make_cuts()
    cut(cuts, open_=False)
    cut(cuts, open_=False, cut_id=2)
    assert voice.released == [None] and cuts.pending
    clock.now += 31
    cuts.tick()
    assert voice.released == [None, None] and not cuts.pending


def test_transcripts_of_utterances_that_ended_before_the_cut_are_not_the_cuts_own():
    cuts, voice, clock, lines = make_cuts()
    cuts.speech_started()
    cuts.speech_stopped()               # an utterance ended, its transcript is on its way ...
    cuts.speech_started()               # ... the next voice starts and cuts the robot
    cut(cuts)
    cuts.transcript(IRRELEVANT)         # the old utterance's transcript
    assert voice.released == []
    cuts.speech_stopped()
    cuts.transcript(IRRELEVANT)         # the interrupter's
    assert voice.released == [TEXT]


def test_noise_without_a_transcript_does_not_shift_later_counts():
    cuts, voice, clock, lines = make_cuts()
    cuts.speech_started()
    cuts.speech_stopped()               # noise: the server never sends a transcript
    clock.now += 20
    cuts.speech_started()
    cut(cuts)
    cuts.speech_stopped()
    cuts.transcript(IRRELEVANT)
    assert voice.released == [TEXT]


def test_the_third_cut_of_a_text_drops_it_and_a_drop_starts_a_new_budget():
    cuts, voice, clock, lines = make_cuts()
    for n in (1, 2):
        cut(cuts, open_=False, cut_id=n)
        cuts.transcript(IRRELEVANT)
        assert voice.released[-1] == TEXT
    cut(cuts, open_=False, cut_id=3)
    assert voice.released[-1] is None and not cuts.pending and "budget" in lines[-1]
    cut(cuts, open_=False, cut_id=4)   # the same text asked again later: a fresh budget
    assert cuts.pending


def test_a_question_that_is_said_again_asks_for_its_answer_again():
    asked = []
    cuts, voice, clock, lines = make_cuts(on_resume=asked.append)
    cut(cuts, text="Shall I look there?", open_=False)
    cuts.transcript(IRRELEVANT)
    assert asked == ["Shall I look there?"]


# ---------------------------------------------------------------- the agent's side

@pytest.fixture(scope="module")
def rva():
    loader = importlib.machinery.SourceFileLoader("realtime_voice_agent_cut", _AGENT)
    spec = importlib.util.spec_from_loader("realtime_voice_agent_cut", loader)
    module = importlib.util.module_from_spec(spec)
    try:
        loader.exec_module(module)
    except ImportError as exc:
        pytest.skip(str(exc))
    return module


class Recorder:
    def __init__(self):
        self.calls = []

    def transcript(self, outcome, uids=()):
        self.calls.append((outcome, list(uids)))

    def heard(self, uid, reply, forward, error=False):
        self.calls.append(("heard", uid, reply, forward, error))

    def speech_started(self):
        self.calls.append("started")

    def speech_stopped(self):
        self.calls.append("stopped")


def make_agent(rva, languages="en"):
    agent = rva.VoiceAgent.__new__(rva.VoiceAgent)
    agent.allowed_languages = rva.LANGUAGE_SETS[languages]
    agent._pending, agent._pending_at, agent._said, agent._busy = "", 0.0, [], False
    agent._speaking, agent._played_until, agent.language, agent.bridge = False, 0.0, "en", True
    agent._asked_at, agent._reasked, agent.now = 0.0, False, 100.0
    agent._clock = lambda: agent.now
    agent.args = types.SimpleNamespace(no_confirm=False, goal_topic="/recognized_speech", transcription_hint="",
                                       languages=languages, utterance_topic="/realtime/utterance", passthrough="off")
    agent.out, agent.published = [], []
    agent._utt_n, agent._utterances, agent._ack_n, agent._session_tag = 0, {}, 0, "t"
    agent._passthrough_instructions = ""
    agent.ros = types.SimpleNamespace(publish=lambda topic, text: agent.published.append((topic, text)))
    agent.voice = types.SimpleNamespace(language="English")
    agent.voice.say = lambda text, resumable=False: agent.out.append(("say", str(text), resumable))
    agent.voice.interrupt = lambda reason="": agent.out.append(("interrupt", reason))
    agent._print = lambda line: None
    agent.cuts = Recorder()
    return agent


def test_what_the_agent_reports_for_each_kind_of_transcript(rva):
    agent = make_agent(rva)
    agent._on_user_text("")
    agent._on_user_text("Oscar is working on it, he will be here soon.")  # passed on in bridge mode: no confirm needed
    agent._on_user_text("Stop!")
    agent._on_user_text("Pick the cup.")                                  # an order: read back, confirm flow
    kinds = [c[0] for c in agent.cuts.calls]
    assert kinds[0] == IRRELEVANT
    assert kinds[1] == PASSED and agent.cuts.calls[1][1] == ["t-1"]
    assert kinds[2] == DROPS
    assert kinds[3] == DROPS
    agent = make_agent(rva)
    agent._on_user_text("日本語です")                                      # another script, no order waiting
    assert agent.cuts.calls[-1][0] == IRRELEVANT
    agent._on_user_text("Pick the cup.")
    agent._on_user_text("日本語です")                                      # while an order waits: its yes misheard
    assert agent.cuts.calls[-1][0] == DROPS


def test_the_agent_drops_a_german_utterance_as_irrelevant_when_only_english_is_allowed(rva):
    agent = make_agent(rva)
    agent._on_user_text("Das ist ein langer deutscher Satz über das Wetter heute.")
    assert agent.cuts.calls[-1][0] == IRRELEVANT


def test_every_passed_on_utterance_carries_an_id_line_with_the_flag_and_none_without(rva):
    agent = make_agent(rva)
    agent._on_user_text("Oscar is working on it, he will be here soon.")
    assert ("/realtime/utterance", '{"id": "t-1", "text": "Oscar is working on it, he will be here soon."}') \
        in agent.published
    topics = [t for t, _ in agent.published]
    assert topics.index("/realtime/utterance") < topics.index("/recognized_speech")  # the id line comes first
    agent = make_agent(rva)
    agent.cuts = None
    agent._on_user_text("Oscar is working on it, he will be here soon.")
    assert "/realtime/utterance" not in [t for t, _ in agent.published]


def test_the_session_tag_is_random_per_start_and_the_counter_is_never_reset(rva):
    source = open(_AGENT).read()
    assert "secrets.token_hex" in source and "self._utt_n = 0" in source.split("_session_tag")[0]
    agent = make_agent(rva)
    agent._on_user_text("Oscar is working on it, he will be here soon.")
    agent._on_user_text("Please tell everybody that the demo starts now.")
    ids = [t for t, _ in agent.published if t == "/realtime/utterance"]
    assert len(ids) == 2 and agent._utt_n == 2


def test_the_runners_heard_line_reaches_the_cut_logic(rva):
    agent = make_agent(rva)
    agent._on_debug('{"kind": "heard", "id": "t-1", "reply": false, "forward": false}')
    agent._on_debug('{"kind": "heard", "id": "t-2", "reply": true, "forward": false}')
    agent._on_debug('{"kind": "heard", "id": "t-3", "error": true}')
    assert agent.cuts.calls == [("heard", "t-1", False, False, False), ("heard", "t-2", True, False, False),
                                ("heard", "t-3", False, False, True)]


def test_only_planner_speech_is_resumable_and_read_backs_are_not(rva):
    agent = make_agent(rva)
    agent.bridge = True
    agent._stamp = lambda *a, **k: None
    agent._on_speak("I will drive to table one. Then I look.")
    assert agent.out[-1] == ("say", "I will drive to table one. Then I look.", True)
    agent.out.clear()
    agent._on_user_text("Pick the cup.")
    assert [o for o in agent.out if o[0] == "say"][0][2] is False
    agent.cuts = None
    agent.out.clear()
    agent._on_speak("Plain.")
    assert agent.out[-1] == ("say", "Plain.", False)


def test_a_resumed_question_opens_its_answer_window_again(rva):
    agent = make_agent(rva)
    agent._on_resumed("Shall I look there?")
    assert agent._asked_at == 100.0
    agent._asked_at = 5.0
    agent._on_resumed("I will look there.")
    assert agent._asked_at == 5.0


def test_a_stop_word_cuts_without_the_hold_and_the_cut_logic_drops(rva):
    agent = make_agent(rva)
    agent._speaking = True
    agent._on_user_text("Stop!")
    assert ("interrupt", "stop word") in agent.out
    assert agent.cuts.calls[-1][0] == DROPS


def test_speech_marks_reach_the_cut_logic(rva):
    agent = make_agent(rva)
    agent._stamp("speech_started")
    agent._stamp("speech_stopped")
    agent._stamp("transcript_done")
    assert agent.cuts.calls == ["started", "stopped"]


def test_the_start_script_and_the_help_name_the_flag():
    script = open(os.path.join(os.path.dirname(__file__), "..", "scripts", "run_voice_agent.sh")).read()
    assert "voice_resume_cut_speech:=true) args+=(--resume-cut-speech)" in script
    source = open(_AGENT).read()
    assert '"--resume-cut-speech"' in source and "REALTIME_RESUME_CUT_SPEECH" in source
    assert 'default=os.environ.get("REALTIME_RESUME_CUT_SPEECH", "1") == "1"' in source  # on in the code (proven)
    assert '"--no-resume-cut-speech"' in source and "voice_resume_cut_speech:=false) args+=(--no-resume-cut-speech)" in script


def build_agent(rva, monkeypatch, *flags):
    """The real VoiceAgent constructor on parsed arguments, with the network, audio and session parts faked."""
    for name in ("REALTIME_RESUME_CUT_SPEECH", "REALTIME_REWORD_CONFIRM", "REALTIME_MODE", "REALTIME_PASSTHROUGH"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("sys.argv", ["realtime_voice_agent", *flags])
    args = rva.parse_args()
    sessions = []

    class Session:
        def __init__(self, *a, **kwargs):
            sessions.append(kwargs)

    class Client:
        def __init__(self, *a):
            self.handlers = []

        def on(self, event, handler):
            self.handlers.append(event)

    monkeypatch.setattr(rva, "RosStringBridge", lambda url: types.SimpleNamespace(publish=lambda *a: None))
    monkeypatch.setattr(rva, "make_engine", lambda a: types.SimpleNamespace(mic_watch=types.SimpleNamespace()))
    monkeypatch.setattr(rva, "resolve_endpoint", lambda *a: ("ws://fake", "key"))
    monkeypatch.setattr(rva, "RealtimeClient", Client)
    monkeypatch.setattr(rva, "VoiceSession", Session)
    return rva.VoiceAgent(args), sessions[0]


def test_flag_off_the_agent_builds_no_cut_logic(rva, monkeypatch):
    agent, session = build_agent(rva, monkeypatch, "--no-resume-cut-speech")
    assert agent.cuts is None and session["resume_cut"] is False
    agent, session = build_agent(rva, monkeypatch, "--no-resume-cut-speech", "--reword-confirm")
    assert agent.cuts is None and session["resume_cut"] is False and agent._reworder is not None
    monkeypatch.setenv("REALTIME_RESUME_CUT_SPEECH", "0")   # the environment switch of the old default
    monkeypatch.setattr("sys.argv", ["realtime_voice_agent"])
    assert rva.parse_args().resume_cut_speech is False
    monkeypatch.setattr("sys.argv", ["realtime_voice_agent", "--resume-cut-speech"])
    assert rva.parse_args().resume_cut_speech is True


def test_the_cut_logic_is_on_by_default(rva, monkeypatch):
    agent, session = build_agent(rva, monkeypatch)
    assert isinstance(agent.cuts, rva.CutResume) and session["resume_cut"] is True


def test_the_flag_builds_the_cut_logic_also_beside_the_reworded_question(rva, monkeypatch):
    agent, session = build_agent(rva, monkeypatch, "--resume-cut-speech")
    assert isinstance(agent.cuts, rva.CutResume) and session["resume_cut"] is True and agent._reworder is None
    agent, session = build_agent(rva, monkeypatch, "--resume-cut-speech", "--reword-confirm")
    assert isinstance(agent.cuts, rva.CutResume) and session["resume_cut"] is True and agent._reworder is not None
    agent, session = build_agent(rva, monkeypatch, "--resume-cut-speech", "--mode", "agent")
    assert agent.cuts is None  # bridge mode only


def test_the_start_script_passes_both_voice_options(tmp_path):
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
        return out.stdout.strip().splitlines()[-1].split()

    both = args_for("voice_resume_cut_speech:=true", "voice_reword_confirm:=true")
    assert "--resume-cut-speech" in both and "--reword-confirm" in both
    off = args_for("voice_resume_cut_speech:=false", "voice_reword_confirm:=false")
    assert "--resume-cut-speech" not in off and "--no-resume-cut-speech" in off and not any("voice_" in a for a in off)
    assert "--resume-cut-speech" not in args_for() and "--no-resume-cut-speech" not in args_for()   # the code default applies


# ---------------------------------------------------------------- the same words passed on twice (rules a and e)

WORDS = "Oscar is working on it, he will be here soon."


def live_cuts(rva):
    """An agent wired to a real cut logic, as in the running agent (the heard lines are fed by the test)."""
    agent = make_agent(rva)
    voice = FakeVoice()
    agent.cuts = CutResume(voice, clock=agent._clock, log=lambda line: None, unique=agent._unique_goal)
    agent._stamp = lambda *a, **k: None
    return agent, agent.cuts, voice


def cut_now(agent, cuts, text=TEXT):
    from realtime_api.cut_resume import CutInfo
    cuts.on_cut(CutInfo(1, text, "loud voice", 2500, False))


def test_words_passed_on_once_resume_with_the_runners_silent_verdict(rva):
    agent, cuts, voice = live_cuts(rva)
    cut_now(agent, cuts)
    agent._on_user_text(WORDS)
    cuts.heard("t-1", False, False)
    assert voice.released == [TEXT]


def test_the_same_words_passed_on_twice_inside_120_s_drop_U1(rva):
    agent, cuts, voice = live_cuts(rva)
    agent._on_user_text(WORDS)          # an earlier twin, no cut then
    agent.now += 60
    cut_now(agent, cuts)
    agent._on_user_text(WORDS.upper())  # case and punctuation do not matter
    cuts.heard("t-2", False, False)
    assert voice.released == [None]


def test_a_twin_that_comes_after_the_cut_but_before_the_verdict_drops_too(rva):
    agent, cuts, voice = live_cuts(rva)
    cut_now(agent, cuts)
    agent._on_user_text(WORDS)
    agent.now += 3
    agent._on_user_text(WORDS)          # said again while the first one waits for its verdict
    assert voice.released == []         # the second transcript is a second id the cut waits for as well
    cuts.heard("t-1", False, False)
    assert voice.released == [None]


def test_the_same_words_121_s_apart_are_not_twins_U2(rva):
    agent, cuts, voice = live_cuts(rva)
    agent._on_user_text(WORDS)
    agent.now += 121
    cut_now(agent, cuts)
    agent._on_user_text(WORDS)
    cuts.heard("t-2", False, False)
    assert voice.released == [TEXT]


def test_a_composed_request_counts_as_a_twin_and_carries_no_id_U7_U9(rva):
    agent, cuts, voice = live_cuts(rva)
    agent._busy = False
    agent._on_tool_call(rva.MOBIPICK_TOOL["name"], {"request": WORDS})
    assert [t for t, _ in agent.published if t != "/realtime/user_transcript"] == ["/recognized_speech"]
    assert agent._goal_log[-1][2] == ""
    agent.now += 20
    cut_now(agent, cuts)
    agent._on_user_text(WORDS)
    cuts.heard("t-1", False, False)
    assert voice.released == [None]


def test_the_history_survives_a_reconnect_and_an_unknown_id_is_not_unique(rva):
    agent, cuts, voice = live_cuts(rva)
    agent._on_user_text(WORDS)
    cuts.connection_lost()
    assert len(agent._goal_log) == 1 and agent._unique_goal("t-1")
    assert not agent._unique_goal("never-published")


def test_the_history_is_forgotten_after_five_minutes(rva):
    agent, cuts, voice = live_cuts(rva)
    agent._on_user_text(WORDS)
    agent.now += 301
    agent._on_user_text("Please tell everybody that the demo starts now.")
    assert len(agent._goal_log) == 1


def test_the_flag_off_keeps_no_history(rva):
    agent = make_agent(rva)
    agent.cuts = None
    agent._on_user_text(WORDS)
    assert getattr(agent, "_goal_log", []) == []


def test_the_goal_topic_bytes_are_the_same_with_the_flag_on_and_off_U11(rva):
    on, off = make_agent(rva), make_agent(rva)
    off.cuts = None
    for agent in (on, off):
        agent._on_user_text(WORDS)
    goals = lambda agent: [(t, m) for t, m in agent.published if t == "/recognized_speech"]
    assert goals(on) == goals(off) == [("/recognized_speech", WORDS)]
