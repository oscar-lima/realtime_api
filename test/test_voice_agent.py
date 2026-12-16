"""Speech bridge rules of scripts/realtime_voice_agent: what is confirmed, in which language."""

import importlib.machinery
import importlib.util
import os
import types

import numpy as np
import pytest

_PATH = os.path.join(os.path.dirname(__file__), "..", "scripts", "realtime_voice_agent")


@pytest.fixture(scope="module")
def rva():
    loader = importlib.machinery.SourceFileLoader("realtime_voice_agent", _PATH)
    spec = importlib.util.spec_from_loader("realtime_voice_agent", loader)
    module = importlib.util.module_from_spec(spec)
    try:
        loader.exec_module(module)
    except ImportError as exc:  # roslibpy or sounddevice missing in this interpreter
        pytest.skip(str(exc))
    return module


def make_agent(rva, languages="en,de,es"):
    agent = rva.VoiceAgent.__new__(rva.VoiceAgent)
    agent.allowed_languages = rva.LANGUAGE_SETS[languages]
    agent._pending, agent._pending_at, agent._said, agent._busy = "", 0.0, [], False
    agent._speaking, agent._played_until, agent.language, agent.bridge = False, 0.0, "en", True
    agent._asked_at, agent._reasked, agent.now = 0.0, False, 100.0
    agent._clock = lambda: agent.now
    agent.voice = types.SimpleNamespace(language="English")
    agent.args = types.SimpleNamespace(no_confirm=False, goal_topic="/recognized_speech",
                                       transcription_hint="", languages=languages)
    agent.out, agent.published = [], []
    agent._utt_n, agent._utterances, agent._ack_n, agent._session_tag = 0, {}, 0, "t"
    agent._passthrough_instructions = ""
    agent.ros = types.SimpleNamespace(
        publish=lambda topic, text: (agent.published.append((topic, text)),
                                     topic == "/recognized_speech" and agent.out.append(("pass", text))))
    agent.voice.answer = lambda instructions: agent.out.append(("answer", instructions))
    agent.voice.say = lambda text: agent.out.append(("say", text))
    agent.voice.interrupt = lambda reason="": agent._speaking and agent.out.append(("interrupt", reason))
    agent._print = lambda line: None
    return agent


def question_spoken(agent, at):
    """The watch loop's bookkeeping when the robot has finished saying the question (no thread runs in these tests)."""
    agent._question_open, agent._question_end = False, at
    agent._played_until = at


def talk(agent, text):
    agent.out = []
    agent._on_user_text(text)
    return agent.out


def test_commands_are_confirmed_in_the_language_spoken(rva):
    agent = make_agent(rva)
    assert talk(agent, "pick the coke") == [("say", "Pick the coke?")]
    assert talk(agent, "yes") == [("pass", "pick the coke"), ("say", "Okay.")]
    assert talk(agent, "coge la coca") == [("say", "¿Coge la coca?")]
    assert agent.voice.language == "Spanish"
    assert talk(agent, "sí") == [("pass", "coge la coca"), ("say", "Vale.")]
    assert talk(agent, "nimm die Cola") == [("say", "Nimm die Cola?")]
    assert talk(agent, "nein") == [("say", "Okay, ich ignoriere es.")]


def test_chat_questions_answers_and_stop_pass_at_once(rva):
    agent = make_agent(rva)
    for text in ["who built you?", "¿quién te construyó?", "Wer hat dich gebaut?", "table 2", "yes", "stop"]:
        assert talk(agent, text) == [("pass", text)]
    assert talk(agent, "cancela") == [("pass", "stop (cancela)")]
    assert talk(agent, "Stopp") == [("pass", "stop (Stopp)")]


def test_misheard_english_verb_in_spanish_is_no_command(rva):
    agent = make_agent(rva)
    text = "Lo que me gustaría es hablar en español, pick"
    assert talk(agent, text) == [("pass", text)]


def test_quoted_words_of_the_person_are_not_taken_for_the_robot_echo(rva):
    agent = make_agent(rva)
    talk(agent, "ve a la mesa 3 y agarra la gelatina")
    agent._speaking = True
    assert talk(agent, "no, ve a la mesa 1 y agarra la gelatina")[0][0] == "say"


def test_conjugated_and_separable_verbs_are_commands(rva):
    for text, language in [("agarraras el azúcar", "es"), ("navegar", "es"), ("Bitte den Cola herbringen", "de"),
                           ("Kannst du die Zuckerbox greifen", "de"), ("picked it up", "en")]:
        assert rva.is_command(text, language), text
    for word in ["cancelo", "stopp", "abbrechen", "cancel", "para"]:
        assert rva.is_stop(word), word


def test_lone_noise_word_asks_again_or_is_confirmed(rva):
    agent = make_agent(rva)
    assert talk(agent, "Agarra el azúcar.") == [("say", "¿Agarra el azúcar?")]
    assert talk(agent, "soup") == [("say", "¿Agarra el azúcar?")]  # "sí" misheard: ask again
    assert talk(agent, "sí") == [("pass", "Agarra el azúcar"), ("say", "Vale.")]
    assert talk(agent, "soup") == []  # idle: a lone noun is noise, dropped
    assert talk(agent, "Haha") == []
    assert talk(agent, "navegar") == [("say", "¿Navegar?")]  # a lone verb is still confirmed


def test_one_word_answer_to_a_question_of_the_robot_passes(rva):
    agent = make_agent(rva)
    agent._busy = True
    agent._on_speak("¿A qué mesa quieres que vaya?")
    agent.out = []
    assert talk(agent, "tres") == [("pass", "tres")]


def test_yes_with_a_new_wording_confirms_the_new_one(rva):
    agent = make_agent(rva)
    talk(agent, "Bitte den Cola herbringen.")
    assert talk(agent, "ja, bring die Cola zum Tisch 2") == [("say", "Bring die Cola zum Tisch 2?")]
    assert talk(agent, "Sí, agarra la gelatina.")[0] == ("say", "¿Agarra la gelatina?")


def test_rejected_command_stays_rejected_after_a_remark(rva):
    agent = make_agent(rva)
    talk(agent, "pick")
    assert talk(agent, "No, it's the real-time API from OpenAI.") == [("pass", "it's the real-time API from OpenAI.")]
    assert talk(agent, "yes") == [("pass", "yes")]  # nothing pending any more: "pick" is not sent


def test_asking_for_a_language_switches_the_voice(rva):
    agent = make_agent(rva)
    talk(agent, "switch german language")
    assert agent.voice.language == "German"
    talk(agent, "habla en español por favor")
    assert agent.voice.language == "Spanish"
    talk(agent, "Sprich bitte Englisch")
    assert agent.voice.language == "English"
    assert rva.requested_language("I speak German at home, where is the ball") == "de"
    assert rva.requested_language("the German car is on table 2") == ""


def test_english_only_ignores_other_languages_and_scripts(rva):
    agent = make_agent(rva, languages="en")
    for noise in ["哈哈哈", "Привет робот", "Donde está la biblioteca?", "Geh zu Tabelle 2, find die KLT dort"]:
        agent._on_user_text(noise)
    assert agent.out == []
    agent._on_user_text("Pick the tennis ball from table 2")
    assert agent.out == [("say", "Pick the tennis ball from table 2?")]
    assert agent.language == "en"


def test_five_languages_allow_italian_and_french(rva):
    agent = make_agent(rva, languages="en,de,es,it,fr")
    agent._on_user_text("Dove è il tavolo con la mela?")
    assert agent.language == "it"
    agent._on_user_text("Où est la table avec la pomme ?")
    assert agent.language == "fr"
    agent.out.clear()
    agent._on_user_text("哈哈哈")
    assert agent.out == []


# Crowded room, SAB demo 2026-09-28 (#190): the utterances below are verbatim from its voice_agent.log.

def test_order_waits_through_room_talk_for_its_yes(rva):
    agent = make_agent(rva, languages="en")
    assert talk(agent, "Give it to me.") == [("say", "Give it to me?")]
    question_spoken(agent, 102.0)  # the question is said
    agent.now = 110.0
    assert talk(agent, "To me, I am at the blue box.") == [("pass", "To me, I am at the blue box.")]
    agent._played_until = 118.0  # the planner answers that
    agent.now = 125.0
    assert talk(agent, "In the blue box.") == [("pass", "In the blue box.")]
    agent.now = 130.0  # 30 s after the order: the old 20 s timeout had dropped it here
    assert talk(agent, "Yes.") == [("pass", "Give it to me"), ("say", "Okay.")]


def test_order_is_dropped_after_quiet_time_to_answer(rva):
    agent = make_agent(rva, languages="en")
    talk(agent, "Explore all the tables.")
    question_spoken(agent, 102.0)
    agent.now = 116.0
    assert agent._pending_order() == "Explore all the tables"
    agent.now = 117.5  # 15.5 s quiet after the question
    # a late yes finds the order gone: the robot says it dropped it (in the watch loop it already has, a moment earlier)
    dropped = "I did not hear a yes in time, so I dropped the order: Explore all the tables."
    lines = []
    agent._print = lines.append
    assert talk(agent, "yes") == [("say", dropped), ("pass", "yes")] and agent._pending == ""
    assert "  x  dropped unconfirmed: Explore all the tables" in lines  # the ride reads this line
    agent._print = lambda line: None
    talk(agent, "Explore all the tables.")
    question_spoken(agent, 180.0)
    agent._speaking, agent.now = True, 250.0  # the robot talks on and on: 60 s after the question at most
    assert agent._pending_order() == ""


def test_a_lone_it_neither_confirms_nor_becomes_a_request(rva):
    agent = make_agent(rva, languages="en")
    talk(agent, "Put it back on the table.")
    assert talk(agent, "Oh.") == []
    assert talk(agent, "It") == [("say", "Put it back on the table?")]  # asked once more
    for _ in range(rva.MAX_REASKS - 1):
        assert talk(agent, "It") == [("say", "Sorry, please say yes or no. Put it back on the table?")]
    assert talk(agent, "It") == []  # then no more repeating
    assert talk(agent, "Ya.") == [("pass", "Put it back on the table"), ("say", "Okay.")]
    assert talk(agent, "It") == []  # idle: a fragment, not a request for the planner
    assert talk(agent, "do it") == [("pass", "do it")]  # two yes words are no fragment


def test_a_yes_heard_as_another_script_asks_again(rva):
    agent = make_agent(rva, languages="en")
    talk(agent, "Insert the pear in the box")
    assert talk(agent, "いや。") == [("say", "Insert the pear in the box?")]
    assert talk(agent, "いや。") == [("say", "Sorry, please say yes or no. Insert the pear in the box?")]
    assert talk(agent, "Yes") == [("pass", "Insert the pear in the box"), ("say", "Okay.")]


def test_the_order_is_read_back_short_and_sent_whole(rva):
    agent = make_agent(rva, languages="en")
    assert talk(agent, "Yeah, thank you very much. Now pick the Pringles.") == [("say", "Pick the Pringles?")]
    assert talk(agent, "Yes") == [("pass", "thank you very much. Now pick the Pringles"), ("say", "Okay.")]
    long = ("The reason why I keep switching it off and on again is because... Okay, so find the red Pringles box "
            "and pick it up.")
    assert talk(agent, long) == [("say", "Find the red Pringles box and pick it up?")]
    for order in ["Actually, don't put it down, just place it, you're fine", "I didn't say no, I said pick it up"]:
        assert rva.read_back(order) == order
    assert rva.read_back("The red cup on table 2. Bring it to me.") == "Bring it to me."
    assert rva.read_back("ahora coge la coca", "es") == "Coge la coca"


def test_an_answer_with_the_robots_words_is_not_its_echo(rva):
    agent = make_agent(rva, languages="en")
    agent._busy = True
    agent._on_speak("I am not sure what you want me to do with the Pringles. Should I pick them up, or insert "
                    "them into the box on table 2?")
    agent._speaking = True
    assert talk(agent, "Pick the Pringles.") == [("say", "Pick the Pringles?")]
    assert talk(agent, "should I pick them up or insert them") == []  # its voice leaking in


def test_a_stop_word_cuts_the_robot_off(rva):
    agent = make_agent(rva, languages="en")
    agent._speaking = True
    assert talk(agent, "Stop!") == [("interrupt", "stop word"), ("pass", "Stop!")]
    agent._speaking = False
    assert talk(agent, "stop") == [("pass", "stop")]


def test_a_muted_microphone_is_reported_and_said_once_in_a_while(rva):
    from realtime_api.duplex_audio import MicWatch

    agent = make_agent(rva, languages="en")
    agent.args.mic_topic, agent.args.dead_mic_say = "/realtime/mic_ok", True
    agent._mic_said_at = agent._mic_ok_at = float("-inf")
    agent.engine = types.SimpleNamespace(mic_watch=MicWatch(5.0, clock=lambda: agent.now))
    agent.ros.publish_bool = lambda topic, value: agent.out.append((topic, value))
    lines = []
    agent._print = lines.append

    def tick(seconds, sound):
        agent.out = []
        agent.now += seconds
        if sound:
            agent.engine.mic_watch.feed(np.ones(160, dtype=np.int16))
        agent._watch_mic()
        return agent.out

    assert tick(0.1, False) == [("/realtime/mic_ok", True)]  # the state goes out at once ...
    assert tick(5.0, False) == [("say", rva.DEAD_MIC_SENTENCE), ("/realtime/mic_ok", False)]
    assert "WARNING" in lines[-1]
    assert tick(0.1, False) == []  # ... and then every 10 s
    assert tick(10.0, False) == [("/realtime/mic_ok", False)]
    assert tick(1.0, True) == [("/realtime/mic_ok", True)] and "again" in lines[-1]
    assert tick(6.0, False) == [("/realtime/mic_ok", False)]  # muted again soon: not said again
    tick(1.0, True)
    assert ("say", rva.DEAD_MIC_SENTENCE) in tick(300.0, False)  # after 5 min it is said again
    agent.args.dead_mic_say = False
    tick(1.0, True)
    assert tick(400.0, False) == [("/realtime/mic_ok", False)]


def serving_agent(rva, monkeypatch, server, tries=3):
    """A voice agent with a real RealtimeClient on a fake websocket server, serving in a thread."""
    import sys
    import threading

    from realtime_api.realtime_client import RealtimeClient, build_session

    monkeypatch.setitem(sys.modules, "websocket", server)
    monkeypatch.setattr(rva, "RECONNECT_WAIT_S", (0.0, 0.05))
    agent = make_agent(rva, languages="en")
    agent.args.reconnect_tries = tries
    agent.args.silence_watchdog, agent._probe_at, agent.session_config = 0.0, None, None
    agent.stop, agent._lost = threading.Event(), threading.Event()
    agent.client = RealtimeClient("ws://test", "token")
    agent.client.on("connection.closed", lambda e: agent._lost.set())
    agent.lines = []
    agent._print = agent.lines.append
    agent.client.connect(build_session("x", language="en"))
    assert agent.client.wait_ready(2)
    result = []
    thread = threading.Thread(target=lambda: result.append(agent._serve()), daemon=True)
    thread.start()
    return agent, thread, result


def wait_for(condition, seconds=3.0):
    import time

    deadline = time.monotonic() + seconds
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.01)
    return condition()


def test_an_expired_session_is_replaced_and_the_agent_keeps_running(rva, monkeypatch):
    import threading

    from test_realtime_client import FakeServer

    server = FakeServer()
    agent, thread, result = serving_agent(rva, monkeypatch, server)
    agent.language, agent.voice.language = "de", "German"
    threading.Timer(0.2, server.connections[0].expire).start()  # the fake server ends the session after 0.2 s
    assert wait_for(lambda: len(server.connections) == 2 and agent.client.session_ready.is_set())
    assert thread.is_alive() and not result
    assert any("session_expired" in line for line in agent.lines)
    assert agent.language == "de" and agent.voice.language == "German"
    server.connections[1].expire()  # and the next hour too
    assert wait_for(lambda: len(server.connections) == 3 and agent.client.session_ready.is_set())
    agent.stop.set()  # Ctrl-C
    agent.client.close()
    thread.join(2)
    assert result == [0]


def test_the_agent_exits_when_no_new_session_opens(rva, monkeypatch):
    from test_realtime_client import FakeServer

    server = FakeServer()
    agent, thread, result = serving_agent(rva, monkeypatch, server, tries=2)

    def refuse(url, header=None, timeout=None):
        raise ConnectionRefusedError("proxy down")

    server.create_connection = refuse
    server.connections[0].expire()
    thread.join(3)
    assert result == [1]
    assert sum("opening a new one" in line for line in agent.lines) == 2 and "exiting" in agent.lines[-1]


def test_a_sentence_that_starts_with_a_stop_word_stops_at_once(rva):
    """#53: "Cancel the inspection on table three" was only steered; with an action verb it was even confirmed."""
    agent = make_agent(rva, languages="en")
    agent._speaking = True
    text = "Cancel and put it back on the table"
    assert talk(agent, text) == [("interrupt", "stop word"), ("pass", text)]
    assert rva.is_stop("Cancel the inspection on table three") and rva.is_stop("Stop. Cancel the current task, please")
    assert not rva.is_stop("Para la mesa dos, coge la coca")      # "para" = "for" at the start of a long sentence
    assert rva.is_stop("para") and rva.is_stop("please stop")
    assert not rva.is_stop("Can you cancel that and pick the pear")  # not at the start


def test_english_only_drops_an_utterance_without_english_words(rva):
    """#176: "Sind Sie located?" passed the English-only filter and the robot answered in German."""
    agent = make_agent(rva, languages="en")
    for text in ["Sind Sie located?", "Wie geht es dir?", "Gracias, muy bien", "Merci beaucoup"]:
        assert talk(agent, text) == [], text
    for text in ["Oscar is working.", "Hi Alex", "Felix Achterheld.", "Pick the Pringles.", "Ya.", "Yes, I did."]:
        assert rva.foreign_only(text) == "", text
    agent = make_agent(rva, languages="en,de,es")
    assert talk(agent, "Danke, sehr gut") == [("pass", "Danke, sehr gut")]   # allowed there


def test_a_silent_session_is_probed_and_replaced(rva, monkeypatch):
    """#25: the server stopped sending events while the socket stayed open; only a restart helped."""
    from test_realtime_client import FakeServer

    server = FakeServer()
    agent, thread, result = serving_agent(rva, monkeypatch, server)
    agent.args.silence_watchdog = 0.3
    agent.session_config = agent.client._session
    monkeypatch.setattr(rva, "WATCHDOG_PROBE_S", 0.3)
    agent._clock = rva.time.monotonic
    first = server.connections[0]
    first.send = lambda data: first.sent.append(rva.json.loads(data))   # a dead session: no answer to anything
    assert wait_for(lambda: len(server.connections) == 2 and agent.client.session_ready.is_set(), 6.0)
    assert any(e["type"] == "session.update" for e in first.sent[1:])      # probed before it was closed
    assert any("silent" in line for line in agent.lines) and thread.is_alive()
    agent.args.silence_watchdog = 0.0                                       # off: nothing more happens
    agent.stop.set()
    agent.client.close()
    thread.join(3)
    assert result == [0] and len(server.connections) == 2



def test_a_lone_hello_is_valid_input(rva):
    agent = make_agent(rva)
    assert talk(agent, "Hello?") == [("pass", "Hello?")]
    assert talk(agent, "Haha") == []  # other lone words stay ignored


def test_misheard_robot_name_is_fixed_and_not_read_back_as_an_order(rva):
    agent = make_agent(rva)
    assert talk(agent, "Hi my pick") == [("pass", "Hi Mobipick")]
    assert talk(agent, "Hi Myopic.") == [("pass", "Hi Mobipick.")]
    assert talk(agent, "pick up my pick") == [("say", "Pick up my pick?")]  # not behind a greeting: an order


def test_natural_confirmation_is_phrased_as_a_question_when_on_and_old_form_when_off(rva):
    agent = make_agent(rva)
    assert talk(agent, "Pick the relay") == [("say", "Pick the relay?")]
    agent = make_agent(rva)
    agent.args.natural_confirm = True
    assert talk(agent, "Pick the relay") == [("say", "Shall I pick the relay?")]
    agent._pending = ""
    assert talk(agent, "Could you please bring me the cup?") == [("say", "Shall I bring you the cup?")]
    assert rva.natural_question("Go to table 2") == "Shall I go to table 2?"
    assert rva.natural_question("The red cup") == ""


def test_natural_confirmation_is_on_by_default_and_can_be_switched_off(rva, monkeypatch):
    monkeypatch.setattr("sys.argv", ["realtime_voice_agent"])
    monkeypatch.delenv("REALTIME_NATURAL_CONFIRM", raising=False)
    assert rva.parse_args().natural_confirm is True
    monkeypatch.setattr("sys.argv", ["realtime_voice_agent", "--no-natural-confirm"])
    assert rva.parse_args().natural_confirm is False
    monkeypatch.setattr("sys.argv", ["realtime_voice_agent"])
    monkeypatch.setenv("REALTIME_NATURAL_CONFIRM", "0")
    assert rva.parse_args().natural_confirm is False


def test_the_name_alone_is_a_greeting_passed_on_like_hello(rva):
    agent = make_agent(rva)
    assert talk(agent, "Mobipick") == [("pass", "Mobipick")]
    assert talk(agent, "Myopic.") == [("pass", "Mobipick.")]  # misheard name, fixed first
    assert talk(agent, "Hello") == [("pass", "Hello")]
    assert talk(agent, "Soup") == []  # other lone words stay noise


def test_default_transcription_hint_is_the_robot_name_and_noise_or_short_answers_pass_unchanged(rva):
    assert rva.TRANSCRIPTION_HINT.startswith("Mobipick")
    agent = make_agent(rva)
    agent.args.transcription_hint = rva.TRANSCRIPTION_HINT
    assert talk(agent, "Mobipick.") == []  # the hint alone came back: unclear speech, no greeting (2026-11-16)
    assert talk(agent, "Agarra el azúcar.") == [("say", "¿Agarra el azúcar?")]
    assert talk(agent, "sí") == [("pass", "Agarra el azúcar"), ("say", "Vale.")]  # not turned into "soup"
    assert talk(agent, "Hi Mobipick") == [("pass", "Hi Mobipick")]


def test_the_hint_is_the_name_alone_and_a_name_heard_for_a_yes_is_not_an_answer(rva):
    hint = rva.TRANSCRIPTION_HINT
    assert rva.words_of(hint) == ["mobipick"]  # the name alone: a long word list made the model echo it (2026-11-04)
    agent = make_agent(rva)
    agent.args.transcription_hint = hint
    assert talk(agent, "Pick the tennis ball.") == [("say", "Pick the tennis ball?")]
    # the yes heard as the name: asked again once, not passed on and not taken as the answer
    assert talk(agent, "Mobipick") == [("say", "Pick the tennis ball?")]
    assert talk(agent, "Yep") == [("pass", "Pick the tennis ball"), ("say", "Okay.")]


def test_the_name_hint_is_left_out_while_an_order_waits_for_its_yes(rva):
    # real robot 2026-11-09: with the hint "Mobipick." every short "yes" came back as "Mobipick"
    agent = make_agent(rva)
    agent.args.transcription_hint = rva.TRANSCRIPTION_HINT
    hinted, plain = {"prompt": "Mobipick."}, {"prompt": ""}
    agent._session_hinted, agent._session_plain, agent.session_config = hinted, plain, hinted
    sent = []
    agent.client = types.SimpleNamespace(update_transcription=sent.append)
    assert talk(agent, "Hi Mobipick") == [("pass", "Hi Mobipick")]
    assert sent == []  # no order waits: the hint stays
    assert talk(agent, "Explore the environment.") == [("say", "Explore the environment?")]
    assert sent == [plain] and agent.session_config is plain  # the answer is transcribed without the hint
    assert talk(agent, "Yes.") == [("pass", "Explore the environment"), ("say", "Okay.")]
    assert sent == [plain, hinted]  # answered: the hint is back
    assert talk(agent, "Pick the coke.") == [("say", "Pick the coke?")]
    assert sent[-1] is plain
    question_spoken(agent, agent.now)
    agent.now += rva.CONFIRM_MAX_S + 1  # no answer: the order is dropped and the next tick brings the hint back
    agent._sync_hint()
    assert sent[-1] is hinted and len(sent) == 4
    agent.args.transcription_hint = ""  # --transcription-hint "": no session updates at all
    talk(agent, "Pick the coke.")
    assert len(sent) == 4


def test_questions_are_answered_at_once_and_only_orders_are_confirmed(rva):
    agent = make_agent(rva)
    assert talk(agent, "Did you pick the coke?") == [("pass", "Did you pick the coke?")]
    assert talk(agent, "Where did you put the coke?") == [("pass", "Where did you put the coke?")]
    assert talk(agent, "¿Dónde dejaste la coca?") == [("pass", "¿Dónde dejaste la coca?")]
    assert talk(agent, "Wo hast du die Cola hingestellt?") == [("pass", "Wo hast du die Cola hingestellt?")]
    assert talk(agent, "Can you pick the coke?") == [("say", "Can you pick the coke?")]  # a polite order
    assert talk(agent, "Pick the coke?") == [("say", "Pick the coke?")]


def test_questions_sentence_wise_after_a_greeting_and_past_tense_without_a_question_mark(rva):
    agent = make_agent(rva)
    for text in ["Did you pick the relay", "What's on the table you inspected?", "What’s on the table you inspected?",
                 "Mobipick, where did you put the relay?", "Hi Mobipick, what's on table 2?",
                 "Wohin soll ich den Kasten stellen?", "Haben Sie die Kiste geholt?"]:
        assert talk(agent, text) == [("pass", text)], text
    assert talk(agent, "Where is the relay? Pick it.") == [("say", "Pick it?")]
    assert talk(agent, "Is the relay on table 2? Pick it.") == [("say", "Pick it?")]
    assert talk(agent, "How about you pick the relay?") == [("say", "How about you pick the relay?")]
    assert talk(agent, "Pick the relay?") == [("say", "Pick the relay?")]
    assert talk(agent, "Could you pick the relay?") == [("say", "Could you pick the relay?")]
    assert talk(agent, "Is the relay on table 2") == [("pass", "Is the relay on table 2")]  # no verb: no confirm
    assert talk(agent, "Is the relay on table 2?") == [("pass", "Is the relay on table 2?")]


def test_acknowledgement_is_off_by_default_and_speaks_before_the_answer_when_on(rva):
    agent = make_agent(rva)
    assert talk(agent, "Who built you?") == [("pass", "Who built you?")]  # --ack off: nothing extra
    for mode in ("always", "questions"):
        agent = make_agent(rva)
        agent.args.ack = mode
        out = talk(agent, "Who built you?")
        assert out[0] == ("pass", "Who built you?") and out[1][0] == "say" and out[1][1] in rva.ACK_PHRASES["en"], mode
    agent = make_agent(rva)
    agent.args.ack = "always"
    assert [o[0] for o in talk(agent, "The weather is nice")] == ["pass", "say"]  # statements too
    agent.args.ack = "questions"
    assert talk(agent, "The weather is nice") == [("pass", "The weather is nice")]  # room talk stays silent
    agent.args.ack = "always"
    agent._speaking = True
    assert talk(agent, "Who built you?") == [("pass", "Who built you?")]  # not over a running voice


def test_acknowledgement_never_doubles_the_reaction_to_an_order_or_a_stop(rva):
    agent = make_agent(rva)
    agent.args.ack = "always"
    assert talk(agent, "pick the coke") == [("say", "Pick the coke?")]  # the read-back is the reaction
    assert talk(agent, "yes") == [("pass", "pick the coke"), ("say", "Okay.")]
    assert [o[0] for o in talk(agent, "stop")] == ["pass"]
    agent.language = "de"
    assert rva.ACK_PHRASES["de"][1] == "Einen Moment."


def route(agent, uid, verdict="chat_static"):
    import json
    agent.out = []
    agent._on_route(json.dumps({"id": uid, "verdict": verdict}))
    return agent.out


def test_passthrough_answers_only_the_router_s_static_chat_verdict_for_the_latest_utterance(rva):
    agent = make_agent(rva)
    agent.args.passthrough = "static_chat"
    agent.args.utterance_topic, agent.args.route_ack_topic = "/realtime/utterance", "/realtime/route_ack"
    agent._passthrough_instructions = "FACTS"
    talk(agent, "Who built you?")
    utt = [m for t, m in agent.published if t == "/realtime/utterance"]
    assert len(utt) == 1 and '"id": "t-1"' in utt[0]
    assert route(agent, "t-1", "chat_live") == [] and route(agent, "t-1", "task") == []
    assert route(agent, "nope") == []  # unknown id
    assert route(agent, "t-1") == [("answer", "FACTS")]
    assert agent.published[-1] == ("/realtime/route_ack", '{"id": "t-1", "taking": true}')
    assert route(agent, "t-1") == []  # used once
    # a stale verdict (older utterance than the latest) and one arriving too late are dropped
    talk(agent, "What is DFKI?")
    talk(agent, "Where are you from?")
    assert route(agent, "t-2") == [] and route(agent, "t-3") == [("answer", "FACTS")]
    talk(agent, "Who is your developer?")
    agent.now += rva.ROUTE_TTL_S + 1
    assert route(agent, "t-4") == []
    # while an order runs the side chat answers, and with the flag off or no facts the chatbot does
    talk(agent, "Who built you?")
    agent._busy = True
    assert route(agent, "t-5") == []
    agent._busy = False
    agent._passthrough_instructions = ""
    assert route(agent, "t-5") == []
    agent.args.passthrough = "off"
    agent._passthrough_instructions = "FACTS"
    assert route(agent, "t-5") == []


def test_passthrough_off_publishes_no_utterance_id(rva):
    agent = make_agent(rva)
    talk(agent, "Who built you?")
    assert "/realtime/utterance" not in [t for t, _ in agent.published]


def test_a_long_custom_hint_heard_back_whole_is_still_dropped_as_a_leak(rva):
    agent = make_agent(rva)
    agent.args.transcription_hint = "Mobipick. affirmative, bitte, bonjour, correct, hello, nope, yeah, yup."
    assert talk(agent, "affirmative, bitte, bonjour, correct, hello, nope, yeah, yup.") == []
    assert talk(agent, "Hello") == [("pass", "Hello")]


def test_latency_marks_print_a_local_time_to_the_millisecond(rva):
    import re
    agent = make_agent(rva)
    lines = []
    agent._print = lines.append
    agent._on_user_text("Hello")  # passes on -> recognized_speech_sent
    agent._on_speak("Hi there.")
    agent._stamp("first_audio_out")
    stamps = [line for line in lines if line.startswith("  t  ")]
    assert [s.split()[-1] for s in stamps] == ["recognized_speech_sent", "speak_received", "first_audio_out"]
    assert all(re.fullmatch(r"  t  \d\d:\d\d:\d\d\.\d{3} \w+", s) for s in stamps)


def test_fast_greeting_is_off_by_default_and_answers_a_bare_greeting_at_once_when_on(rva):
    agent = make_agent(rva)
    agent.args.ack = "always"
    out = talk(agent, "Hi Mobipick.")  # off: to the planner, with the acknowledgement
    assert out[0] == ("pass", "Hi Mobipick.") and out[1][1] in rva.ACK_PHRASES["en"]
    agent.args.fast_greeting = True
    first = rva.GREETING_REPLIES["en"][0]
    assert talk(agent, "Hi Mobipick.") == [("say", first)]  # no planner, no acknowledgement
    assert talk(agent, "Hello") == [("say", rva.GREETING_REPLIES["en"][1])]
    assert talk(agent, "Mobipick.") == [("say", first)]  # the name alone, the wake word
    assert talk(agent, "Hey, Mobipick!") == [("say", rva.GREETING_REPLIES["en"][1])]
    assert talk(agent, "hi my pick") == [("say", first)]  # the misheard name is fixed first
    agent.language = "es"  # set by the person's last Spanish sentence
    assert talk(agent, "Hola Mobipick") == [("say", rva.GREETING_REPLIES["es"][1])]
    to_planner = [text for topic, text in agent.published if topic == "/recognized_speech"]
    assert to_planner == ["Hi Mobipick."]  # only the one from before the switch


def test_fast_greeting_leaves_requests_running_orders_and_waiting_yes_alone(rva):
    agent = make_agent(rva)
    agent.args.fast_greeting = True
    assert talk(agent, "Hi Mobipick, who built you?") == [("pass", "Hi Mobipick, who built you?")]
    assert talk(agent, "Hi Mobipick, pick the coke") == [("say", "Hi Mobipick, pick the coke?")]
    assert talk(agent, "Mobipick") == [("say", "Hi Mobipick, pick the coke?")]  # a yep heard as the name: asked again
    agent._pending = ""
    agent._busy = True
    assert talk(agent, "Hello") == [("pass", "Hello")]  # an order runs: an event for it, as before
    assert not rva.is_bare_greeting("") and not rva.is_bare_greeting("hello there")


def test_voice_marks_find_start_and_end_of_voice_by_our_own_level():
    from realtime_api.voice_session import VOICE_GAP_FRAMES, VoiceMarks

    marks = VoiceMarks()
    seen = [marks.feed(-80.0, 0.0)]
    seen += [marks.feed(-30.0, 1.0), marks.feed(-30.0, 1.01)]
    seen += [marks.feed(-80.0, 1.02 + i / 100) for i in range(VOICE_GAP_FRAMES)]
    assert [s for s in seen if s] == ["start", "end"]
    assert marks.last_voice == 1.01  # the end carries the time of the last loud frame


def test_turn_end_eagerness_defaults_to_high_and_low_stays_selectable(monkeypatch):
    import argparse
    from realtime_api.app import add_api_args
    monkeypatch.delenv("REALTIME_VAD_EAGERNESS", raising=False)
    p = argparse.ArgumentParser()
    add_api_args(p)
    assert p.parse_args([]).vad_eagerness == "high"
    assert p.parse_args(["--vad-eagerness", "low"]).vad_eagerness == "low"


@pytest.mark.parametrize("text", ["I said yes already.", "I already said yes", "I told you yes.", "I said yes",
                                  "I already answered yes please"])
def test_a_yes_that_points_back_at_the_first_one_confirms(rva, text):
    assert rva.yes_or_no(text) == ("yes", "")


@pytest.mark.parametrize("text", ["Did I say yes?", "I said no already.", "I said yes to the cup but pick the bowl instead",
                                  "I said it already.", "What did I say, yes", "Mobipick.", "I said yes, no wait",
                                  "already", "She said yes to the other robot already", "Should I say yes"])
def test_a_remark_that_only_mentions_yes_does_not_confirm(rva, text):
    assert rva.yes_or_no(text)[0] != "yes"


def test_the_plain_answers_are_unchanged(rva):
    assert rva.yes_or_no("Yes.") == ("yes", "")
    assert rva.yes_or_no("Yes, pick the sugar box")[0] == "yes"
    assert rva.yes_or_no("No, pick the sugar box") == ("no", "pick the sugar box")
    assert rva.yes_or_no("Mobipick") == ("", "Mobipick")


def test_i_said_yes_already_confirms_the_pending_order(rva):
    agent = make_agent(rva)
    agent._pending, agent._pending_at = "Explore the environment", agent.now
    agent.now += 5
    agent._confirm("I said yes already.")
    assert ("/recognized_speech", "Explore the environment") in agent.published
    assert agent._pending == ""


def test_a_misheard_yes_gets_the_question_again_up_to_three_times_then_a_yes_still_confirms(rva):
    # real robot 2026-11-09: asked again once, then silence; the yes heard as "Mobipick" lost the order
    agent = make_agent(rva)
    assert talk(agent, "Explore the environment.") == [("say", "Explore the environment?")]
    assert talk(agent, "Mobipick.") == [("say", "Explore the environment?")]
    assert talk(agent, "Mobipick.") == [("say", "Sorry, please say yes or no. Explore the environment?")]
    assert talk(agent, "Soup") == [("say", "Sorry, please say yes or no. Explore the environment?")]
    assert talk(agent, "Mobipick.") == []  # three times asked again: room talk does not keep it talking
    assert talk(agent, "I said yes already.") == [("pass", "Explore the environment"), ("say", "Okay.")]
    assert talk(agent, "Pick the coke.") == [("say", "Pick the coke?")]  # a new order starts the count again
    assert talk(agent, "Mobipick.") == [("say", "Pick the coke?")]


def test_the_again_phrase_is_the_robots_own_words(rva):
    agent = make_agent(rva)
    talk(agent, "Explore the environment.")
    talk(agent, "Mobipick.")
    talk(agent, "Mobipick.")
    assert agent._said[-1][1] == "Sorry, please say yes or no. ?"
    assert all("again" in phrases for phrases in rva.PHRASES.values())


@pytest.mark.parametrize("text", [
    "Grasp the banana.", "Get the coke.", "Hold the cup.", "Retrieve the relay from table 2.", "Collect the screws.",
    "Remove the box from the table.", "Fetch the sugar box.", "Bring me the banana.", "Carry the box to table 3.",
    "Put the cup on table 1.", "Place the pear in the box.", "Drop it.", "Move to table 2.", "Go to table 1.",
    "Drive to the kitchen.", "Open the gripper.", "Close the gripper.", "Lift the banana.", "Grip the handle.",
    "Lower the arm.", "Raise the arm.", "Follow me.", "Approach table 2.", "Pour the water.", "Throw it away.",
    "Placing the cup on table 1 please.", "Can you grasp the banana?"])
def test_motion_orders_in_english_ask_for_confirmation(rva, text):
    # real robot 2026-11-09: "Grasp the banana." went straight to the planner and the robot moved
    agent = make_agent(rva, languages="en")
    out = talk(agent, text)
    assert len(out) == 1 and out[0][0] == "say" and agent._pending, (text, out)


@pytest.mark.parametrize("language,text", [
    ("es", "Sujeta el plátano."), ("es", "Quita la caja de la mesa."), ("es", "Saca la lata de la caja."),
    ("es", "Consigue la coca."), ("es", "Empuja la caja."), ("es", "Retira el vaso."),
    ("de", "Fass die Banane an."), ("de", "Entferne die Kiste."), ("de", "Sammel die Schrauben ein."),
    ("de", "Beweg dich zum Tisch."), ("de", "Schieb die Kiste weg."), ("de", "Pack die Banane ein."), ("de", "Dreh dich um."),
    ("it", "Prendi la banana."), ("it", "Afferra la banana."), ("it", "Porta la scatola al tavolo due."),
    ("it", "Metti la tazza sul tavolo."), ("it", "Vai al tavolo uno."),
    ("fr", "Prends la banane."), ("fr", "Attrape la banane."), ("fr", "Pose la tasse sur la table."),
    ("fr", "Apporte-moi la boîte."), ("fr", "Va à la table deux."), ("fr", "Ramasse la banane.")])
def test_motion_orders_in_other_languages_ask_for_confirmation(rva, language, text):
    assert rva.is_order(text, language), (language, text)


@pytest.mark.parametrize("text", ["I got it.", "Good point.", "All set.", "Thank you.", "Tell me about you."])
def test_english_chat_is_still_no_order(rva, text):
    assert not rva.is_order(text, "en")


@pytest.mark.parametrize("language,text", [("es", "Háblame acerca de ti."), ("it", "Posso farti una domanda"),
                                           ("de", "Das reicht.")])
def test_other_language_chat_is_still_no_order(rva, language, text):
    assert not rva.is_order(text, language)


@pytest.mark.parametrize("text,verb", [("Gras the strawberry.", "grasp"), ("Grasb the banana", "grasp"),
                                       ("Please fech the cup.", "fetch"), ("Retrive the relay.", "retrieve"),
                                       ("Bing me the banana.", "bring"), ("Hi Mobipick, grap the banana.", "")])
def test_a_misheard_order_verb_at_the_start_is_taken_for_the_verb(rva, text, verb):
    # real robot 2026-11-09 16:21: "Gras the strawberry." went to the planner without the read-back
    first = text.split(",")[-1]
    assert rva.fuzzy_order_verb(first) == verb or (verb == "" and rva.is_order(text, "en"))


def test_gras_the_strawberry_is_read_back(rva):
    agent = make_agent(rva, languages="en")
    assert talk(agent, "Gras the strawberry.") == [("say", "Gras the strawberry?")]
    assert talk(agent, "Yes.") == [("pass", "Gras the strawberry"), ("say", "Okay.")]


@pytest.mark.parametrize("text", ["Clear.", "Being a robot must be fun.", "Each table has a box.", "Story time.",
                                  "Power is low.", "Thanks a lot.", "Great, thank you.", "Where is the plate?",
                                  "I bought a banana.", "Score!", "Fine.", "Sure thing.", "Mobipick."])
def test_chat_near_an_order_verb_stays_chat(rva, text):
    assert not rva.is_order(text, "en"), text


def test_the_name_hint_is_left_out_while_an_order_runs_or_the_planner_listens(rva):
    agent = make_agent(rva, languages="en")
    agent.args.transcription_hint = rva.TRANSCRIPTION_HINT
    hinted, plain = {"prompt": "Mobipick."}, {"prompt": ""}
    agent._session_hinted, agent._session_plain, agent.session_config = hinted, plain, hinted
    agent._planner_listening = False
    sent = []
    agent.client = types.SimpleNamespace(update_transcription=sent.append)
    agent._on_debug('{"kind": "act", "text": "5) listen"}')  # the planner asks "Shall I go and check?"
    assert sent == [plain]
    agent._on_debug('{"kind": "act", "text": "listen -> yes"}')
    assert sent == [plain, hinted]
    agent._on_busy(True)  # an order runs: its questions and a stop come without the hint
    assert sent[-1] is plain
    agent._on_busy(False)
    assert sent[-1] is hinted and len(sent) == 4


@pytest.mark.parametrize("text", [
    "Do the same with the can soup.", "Do the same with the banana.", "Same with the strawberry.",
    "The same for table 2.", "Again.", "Once again.", "Do it again.", "Try again, it's really there.",
    "Repeat that.", "One more time.", "Now the banana.", "And now the other one.", "The other one too.",
    "Okay, now the relay.", "Keep going.", "The next one."])
def test_follow_up_orders_without_a_verb_are_read_back(rva, text):
    # real robot 2026-11-09 16:30: "Do the same with the can soup." went unread to the planner, the robot drove off
    agent = make_agent(rva, languages="en")
    out = talk(agent, text)
    assert len(out) == 1 and out[0][0] == "say" and agent._pending, (text, out)


@pytest.mark.parametrize("language,text", [
    ("it", "Fai lo stesso con la banana."), ("it", "Di nuovo."), ("it", "Ancora una volta."), ("it", "Ora la banana."),
    ("fr", "Fais pareil avec la banane."), ("fr", "Pareil avec la fraise."), ("fr", "Encore."),
    ("fr", "Encore une fois."), ("fr", "Maintenant la banane."), ("es", "Haz lo mismo con la lata."),
    ("es", "Otra vez."), ("de", "Mach das gleiche mit der Dose."), ("de", "Nochmal.")])
def test_follow_up_orders_in_other_languages(rva, language, text):
    assert rva.is_order(text, language), (language, text)


@pytest.mark.parametrize("text", [
    "Nice to see you again.", "Is it the same?", "The same to you.", "Now the table is empty.",
    "Same here.", "Thank you again.", "What did you do again?", "Now I understand.", "It is the same thing."])
def test_chat_with_same_or_again_stays_chat(rva, text):
    assert not rva.is_order(text, "en"), text


@pytest.mark.parametrize("text", [
    "You need to stop doing what you're doing in table three.", "Stop.", "Stop it.", "You need to stop.",
    "Please stop doing that.", "Halt.", "Freeze!", "Abort.", "Okay robot, please stop now and wait.",
    "No, no, stop!", "Press the stop button.", "Mobipick, stop moving the arm.", "Why did you stop?",
    "Fermati.", "Per favore fermati adesso.", "Arrête-toi.", "Tu dois arrêter maintenant.", "Detente por favor.",
    "Tienes que detenerte ahora.", "Stopp.", "Du musst sofort anhalten.", "Hör auf damit."])
def test_a_clear_stop_inside_a_sentence_stops(rva, text):
    # real robot 2026-11-09 16:34: the robot stopped only 10 s later, through the planner
    assert rva.is_stop(text), text


@pytest.mark.parametrize("text", [
    "Don't stop.", "Never stop learning.", "Where is the bus stop?", "That song is non-stop.", "Stop by later?",
    "Please don't ever stop.", "Ne t'arrête pas.", "No te detengas.", "Non fermarti.", "Hör nicht auf.",
    "The next stop is table two.", "Para la mesa dos, coge la coca", "Can you cancel that and pick the pear",
    "Das ist halt so, weil der Tisch voll ist."])
def test_a_negated_stop_or_the_noun_does_not_stop(rva, text):
    assert not rva.is_stop(text), text


def test_a_stop_inside_a_sentence_reaches_the_planner_as_a_leading_stop(rva):
    agent = make_agent(rva, languages="en")
    agent._busy, agent._speaking = True, True
    text = "You need to stop doing what you're doing in table three."
    assert talk(agent, text) == [("interrupt", "stop word"), ("pass", f"stop ({text})")]
    assert talk(agent, "Stop it.") == [("interrupt", "stop word"), ("pass", "Stop it.")]


@pytest.mark.parametrize("text,stop", [
    ("The protective stop is released. You can move the arm now.", False), ("Where is the emergency stop?", False),
    ("And tell me where is the emergency stop button.", False), ("Emergency stop!", True),
    ("Press the emergency stop button.", True)])
def test_the_emergency_stop_as_a_noun_does_not_stop(rva, text, stop):
    # replay of the voice logs 2026-11-09: these remarks would have stopped the robot
    assert rva.is_stop(text) == stop, text


@pytest.mark.parametrize("text", ["Ah, yes.", "Uh, yes", "Oh yes!", "Um, uh, yes please", "Mm-hmm, yes", "Uh-huh. Yes."])
def test_a_leading_filler_does_not_hide_the_yes(rva, text):
    assert rva.yes_or_no(text)[0] == "yes"


def test_a_leading_filler_does_not_hide_the_no_and_its_correction(rva):
    assert rva.yes_or_no("Uh, no, table two") == ("no", "table two")
    assert rva.yes_or_no("Ah, no.") == ("no", "")


@pytest.mark.parametrize("text", ["mhm", "Mm-hmm.", "uh", "Ah, go to table two", "Oh, pick the relay", "Hmm, the cup"])
def test_a_filler_alone_or_before_a_request_is_not_an_answer(rva, text):
    assert rva.yes_or_no(text) == ("", text)


@pytest.mark.parametrize("order, question", [
    ("You are holding the red apple, insert it into the box", "Shall I insert the red apple into the box?"),
    ("Please can you go to table three", "Shall I go to table three?"),
    ("The red cup. Bring it to me.", "Shall I bring the red cup to you?"),
    ("Pick the relay", "Shall I pick the relay?"),
    ("Thank you very much. Now pick the Pringles", "Shall I pick the Pringles?"),
    ("You see the relay. Pick it and put it on table 2.", "Shall I pick the relay and put it on table 2?"),
    ("Pick it up", "Shall I pick it up?"),
])
def test_the_confirmation_names_the_action_from_the_first_verb_and_resolves_a_bare_it(rva, order, question):
    assert rva.natural_question(order) == question


def test_no_action_verb_gives_no_natural_question_but_a_plain_heard_question(rva):
    order = "You are holding the red apple inserted into the box"
    assert rva.natural_question(order) == ""
    assert rva.heard_question(order) == "I heard: You are holding the red apple inserted into the box. Shall I do that?"


def test_a_bare_it_with_nothing_named_before_it_is_not_guessed(rva):
    assert rva.natural_question("You are in the lab, pick it up") == ""


def test_the_agent_asks_what_it_heard_when_no_verb_is_recognised_under_natural_confirm(rva):
    agent = make_agent(rva)
    agent.args.natural_confirm = True
    said = talk(agent, "You are holding the red apple, insert it into the box")
    assert said == [("say", "Shall I insert the red apple into the box?")]


def test_the_hint_alone_heard_back_while_it_is_sent_is_a_leak_not_a_greeting(rva):
    # real robot 2026-11-16: "How are you?" came back as "Mobipick." three times and got "Hi, I'm listening."
    agent = make_agent(rva)
    agent.args.transcription_hint = rva.TRANSCRIPTION_HINT
    agent.args.fast_greeting = True
    agent._say_self = lambda text, **_kw: agent.out.append(("say", text))
    for heard in ("Mobipick.", "Mobipick", "mobipick!", "Mobipick. Mobipick.", "Myopic."):
        assert talk(agent, heard) == [], heard
    assert agent.published[-1] == ("/realtime/user_transcript", "Myopic.")  # still logged as heard
    assert talk(agent, "Hi Mobipick.")[0] == ("say", rva.GREETING_REPLIES["en"][0])
    assert talk(agent, "Pick the coke.") == [("say", "Pick the coke?")]
    # an order waits for its yes: the hint is not sent, so the name is a misheard yes and the question comes again
    assert talk(agent, "Mobipick") == [("say", "Pick the coke?")]


def test_without_a_hint_the_name_alone_stays_a_greeting(rva):
    agent = make_agent(rva)
    assert talk(agent, "Mobipick.") == [("pass", "Mobipick.")]
    assert rva.is_hint_alone("Mobipick.", "") is False
    assert rva.is_hint_alone("", "Mobipick.") is False
    assert rva.is_hint_alone("Hello", "Mobipick. hello, yes") is False  # one word of a longer hint is the person's


# An order that waits for its yes is not lost while the robot is still talking, and a dropped order is said aloud.

def test_the_minute_to_answer_starts_when_the_question_has_been_spoken(rva):
    agent = make_agent(rva, languages="en")
    assert talk(agent, "Pick the pear.") == [("say", "Pick the pear?")]
    agent._speaking = True
    agent.now = 100.0 + rva.CONFIRM_MAX_S + 30.0  # the robot explained for 90 s; the question is still queued
    assert agent._pending_order() == "Pick the pear"
    question_spoken(agent, agent.now)  # now the question is said
    agent._speaking = False
    agent.now += 10.0
    assert talk(agent, "Yes.") == [("pass", "Pick the pear"), ("say", "Okay.")]


def test_a_question_that_is_never_spoken_does_not_hold_the_order_for_ever(rva):
    agent = make_agent(rva, languages="en")
    talk(agent, "Pick the pear.")
    agent.now = 100.0 + rva.CONFIRM_SPOKEN_CAP_S + 1
    assert agent._pending_order() == ""


def test_a_dropped_order_is_said_in_one_sentence(rva):
    agent = make_agent(rva, languages="en")
    talk(agent, "Pick the pear.")
    question_spoken(agent, 102.0)
    agent.out = []
    agent.now = 102.0 + rva.CONFIRM_REPLY_S + 1  # no answer for a quarter minute after the question
    agent._expire_pending()
    assert agent._pending == ""
    assert agent.out == [("say", "I did not hear a yes in time, so I dropped the order: Pick the pear.")]
    agent.out = []
    agent._expire_pending()  # said once only
    assert agent.out == []


def test_a_waiting_order_is_not_announced_as_dropped(rva):
    agent = make_agent(rva, languages="en")
    talk(agent, "Pick the pear.")
    question_spoken(agent, 102.0)
    agent.out = []
    agent.now = 105.0
    agent._expire_pending()
    assert agent._pending == "Pick the pear" and agent.out == []


def test_the_dropped_sentence_exists_in_every_language(rva):
    for language, phrases in rva.PHRASES.items():
        assert "{}" in phrases["dropped"], language


def test_the_minute_starts_only_when_the_voice_has_nothing_more_to_say(rva):
    agent = make_agent(rva, languages="en")
    talk(agent, "Pick the pear.")
    assert agent._question_open
    agent.now = 120.0
    agent.voice.response_active = True  # an answer is still streaming behind the voice that just stopped
    agent._note_voice_stopped()
    assert agent._question_open and agent._question_end is None and agent._played_until == 120.0
    agent.voice.response_active, agent.voice._say_queue = False, ["another sentence"]  # a sentence is queued
    agent.now = 125.0
    agent._note_voice_stopped()
    assert agent._question_open and agent._question_end is None
    agent.voice._say_queue = []  # nothing left: that stop was the end of the question
    agent.now = 130.0
    agent._note_voice_stopped()
    assert not agent._question_open and agent._question_end == 130.0
    agent.now = 130.0 + rva.CONFIRM_MAX_S - 1
    agent._speaking = True
    assert agent._pending_order() == "Pick the pear"


def test_a_yes_never_runs_an_order_the_robot_just_called_dropped(rva):
    """The watch thread drops the order between the look at it and the yes taking it (boundary of the minute)."""
    agent = make_agent(rva, languages="en")
    talk(agent, "Pick the pear.")
    question_spoken(agent, 102.0)
    agent.now = 102.0 + rva.CONFIRM_REPLY_S - 0.01
    real = agent._pending_order
    seen = []

    def look():
        order = real()
        if not seen:
            seen.append(order)
            agent.now += 0.02  # the clock passes the boundary right after the look
            agent._expire_pending()  # the watch thread says "dropped"
        return order

    agent._pending_order = look
    agent.out = []
    agent._on_user_text("yes")
    assert ("pass", "Pick the pear") not in agent.out
    assert [o for o in agent.out if o[0] == "say" and "dropped" in o[1]]


def test_a_new_order_replaces_the_pending_one_without_a_dropped_sentence(rva):
    agent = make_agent(rva, languages="en")
    talk(agent, "Pick the pear.")
    question_spoken(agent, 102.0)
    agent.now = 105.0
    out = talk(agent, "Pick the apple.")
    assert not [o for o in out if "dropped" in o[1]]
    assert agent._pending == "Pick the apple"


def test_unrelated_speech_ending_does_not_mark_a_not_yet_queued_question_spoken(rva):
    agent = make_agent(rva, languages="en")
    agent._question_end = None
    agent._question_open, agent._question_unqueued = True, True  # the reword is still being made
    agent.voice = types.SimpleNamespace(response_active=False, _say_queue=[])
    agent._pending, agent._pending_at = "Pick the pear", 100.0
    agent._note_voice_stopped()  # an earlier, unrelated sentence ends
    assert agent._question_open and agent._question_end is None
    lines = []
    agent._print = lines.append
    agent._question_unqueued = False  # the question is queued and spoken
    agent._note_voice_stopped()
    assert not agent._question_open and agent._question_end is not None
    # the ride reads the time to answer here
    assert lines == ["  ?  question spoken: dropped after 15 s of quiet, 60 s at most: Pick the pear"]
    agent._note_voice_stopped()  # a later sentence ending is not the question's end again
    assert len(lines) == 1


@pytest.mark.parametrize("answer", ["yes", "no"])
def test_an_answer_before_the_question_ends_prints_no_question_spoken_line(rva, answer):
    agent = make_agent(rva, languages="en")
    agent._question_end = None
    agent.voice.response_active, agent.voice._say_queue = False, []  # nothing streams or waits to be said
    talk(agent, "Pick the pear.")
    agent._question_unqueued = False  # the question is queued and being spoken
    assert agent._question_open and agent._pending == "Pick the pear"
    talk(agent, answer)  # said over the question
    assert agent._pending == ""
    lines = []
    agent._print = lines.append
    agent._note_voice_stopped()  # the robot's next sentence ends
    assert not [line for line in lines if "question spoken" in line]


def test_a_yes_that_looked_at_an_order_replaced_meanwhile_runs_neither_order(rva):
    agent = make_agent(rva, languages="en")
    talk(agent, "Pick the pear.")
    question_spoken(agent, 101.0)
    agent.now = 103.0
    say_dropped = agent._say_dropped

    def replace_meanwhile(dropped):
        agent._say_dropped = say_dropped
        agent._on_user_text("Pick the apple.")  # a new order lands between the yes's look and its taking
        say_dropped(dropped)

    agent._say_dropped = replace_meanwhile
    agent.out = []
    agent._on_user_text("yes")
    assert not [o for o in agent.out if o[0] == "pass"]  # the yes looked at the pear: it neither runs it nor the apple
    assert agent._pending == "Pick the apple"


def test_a_yes_after_expiry_and_the_same_order_again_does_not_run_the_new_order_unasked(rva):
    agent = make_agent(rva, languages="en")
    talk(agent, "Pick the pear.")
    question_spoken(agent, 102.0)
    agent.now = 105.0
    real = agent._say_dropped

    def after_the_look(order):
        real(order)
        if not agent.out:  # first call: the watch thread now expires the order and the person says it again
            agent.now = 102.0 + rva.CONFIRM_REPLY_S + 1
            agent._expire_pending()
            agent._on_user_text("Pick the pear.")  # the real path: its own generation bump, not one done by hand

    agent._say_dropped = after_the_look
    agent.out = []
    agent._on_user_text("yes")
    assert ("pass", "Pick the pear") not in agent.out
    assert agent._pending == "Pick the pear"  # still waiting for its own yes


def test_a_sentence_ending_while_the_question_is_asked_does_not_start_the_minute(rva):
    agent = make_agent(rva, languages="en")
    agent.voice = types.SimpleNamespace(response_active=False, _say_queue=[], language="English",
                                        say=lambda text: None)
    agent._sync_hint = lambda: agent._note_voice_stopped()  # an earlier sentence ends inside the hint sync
    agent._pending = "Pick the pear"
    agent._ask("Pick the pear")
    assert agent._question_open and agent._question_end is None
    agent._note_voice_stopped()  # the question itself ends
    assert not agent._question_open and agent._question_end is not None


def reword_agent(rva, question="Shall I pick the pear?"):
    """An agent with a stub reworder and a _spawn that keeps the work for the test to run (no thread)."""
    agent = make_agent(rva, languages="en")
    agent.voice = types.SimpleNamespace(response_active=False, _say_queue=[], language="English",
                                        say=lambda text: None)
    agent._sync_hint = lambda: None
    agent._ask_n = 0
    agent._reworder = types.SimpleNamespace(cached=lambda order, language: None,
                                            question=lambda order, language, name: question)
    agent.spawned = []
    agent._spawn = agent.spawned.append
    return agent


def test_the_unqueued_mark_is_cleared_when_the_reworded_question_is_queued(rva):
    agent = reword_agent(rva)
    agent._pending = "Pick the pear"
    agent._ask("Pick the pear")
    assert agent._question_unqueued  # the model call is still to come
    agent.spawned[0]()
    assert not agent._question_unqueued


def test_the_unqueued_mark_is_cleared_when_the_reworded_question_fails(rva):
    agent = reword_agent(rva)
    agent._pending = "Pick the pear"

    def boom(order, language, name):
        raise RuntimeError("model down")

    agent._reworder.question = boom
    agent._ask("Pick the pear")
    with pytest.raises(RuntimeError):
        agent.spawned[0]()
    assert not agent._question_unqueued  # the finally: the mark never stays set


def test_an_older_reword_ending_after_a_newer_question_keeps_the_newer_mark(rva):
    agent = reword_agent(rva)
    agent._pending = "Pick the pear"
    agent._ask("Pick the pear")
    agent._ask("Pick the pear")  # a second question before the first model call came back
    assert len(agent.spawned) == 2 and agent._question_unqueued
    agent.spawned[0]()  # the older one ends: not the newer question's end
    assert agent._question_unqueued
    agent.spawned[1]()
    assert not agent._question_unqueued


def watch_agent(rva, speaking=False):
    agent = make_agent(rva, languages="en")
    agent._speaking, agent.cuts = speaking, None
    agent._watch_mic = lambda: None
    agent.engine = types.SimpleNamespace(is_playing=lambda: agent._speaking)
    agent.ros.publish_bool = lambda topic, value: None
    return agent


def test_one_watch_tick_drops_an_expired_order_and_says_so_once_without_an_utterance(rva):
    agent = watch_agent(rva)
    talk(agent, "Pick the pear.")
    question_spoken(agent, 102.0)
    agent.now = 102.0 + rva.CONFIRM_MAX_S + 1
    agent.out = []
    agent._watch_tick()
    assert agent._pending == ""
    assert sum(o[0] == "say" for o in agent.out) == 1
    agent.out = []
    agent._watch_tick()
    assert agent.out == []  # a second tick has nothing left to say


def test_a_watch_tick_does_not_drop_an_order_while_the_robot_is_speaking(rva):
    agent = watch_agent(rva, speaking=True)
    talk(agent, "Pick the pear.")
    question_spoken(agent, 102.0)
    agent.now = 102.0 + rva.CONFIRM_MAX_S + 1
    agent.out = []
    agent._watch_tick()
    assert agent._pending == "Pick the pear" and agent.out == []


def test_no_acknowledgement_claims_that_the_robot_understood(rva):
    # said before any agent has read the words: real robot 2026-11-10, "Understood." after "Now eat the strawberry."
    claims = {"understood", "entendido", "verstanden", "capito", "compris", "got it", "will do", "okay", "ok", "on it",
              "sure", "claro", "klar", "certo", "d'accord", "vale"}
    assert set(rva.ACK_PHRASES) == set(rva.PHRASES)   # one rotation per language the bridge speaks
    for language, phrases in rva.ACK_PHRASES.items():
        assert len(set(phrases)) == len(phrases) >= 2, language
        for phrase in phrases:
            words = phrase.lower().rstrip(".!").replace(",", "")
            assert not any(words == claim or words.startswith(claim + " ") for claim in claims), (language, phrase)


def test_every_acknowledgement_in_turn_is_a_thinking_phrase(rva):
    agent = make_agent(rva)
    agent.args.ack = "always"
    said = [talk(agent, f"Question number {n}?")[1][1] for n in range(6)]
    assert set(said) == set(rva.ACK_PHRASES["en"]) and "Understood." not in said


def test_each_language_rotates_three_distinct_thinking_phrases(rva):
    # a rotation of two repeats too often in a long session; dropping one phrase must fail a test
    assert {language: len(set(phrases)) for language, phrases in rva.ACK_PHRASES.items()} == {
        language: 3 for language in rva.PHRASES}
    agent = make_agent(rva)
    agent.args.ack = "always"
    said = [talk(agent, f"Question number {n}?")[1][1] for n in range(3)]
    assert len(set(said)) == 3, said
