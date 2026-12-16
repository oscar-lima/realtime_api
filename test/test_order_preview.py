"""--order-preview (off by default): while an order waits for the person's yes, the planner side hears it once on the
preview topic and a cancel when the order ends without a yes; the yes path (the order text on the goal topic) is the
same as without the flag."""

import json

from test_voice_agent import make_agent, question_spoken, rva, talk, watch_agent  # noqa: F401 - rva is a fixture

TOPIC = "/mobipick_gpt/order_preview"


def preview_agent(rva, on=True):
    agent = make_agent(rva)
    agent.args.order_preview, agent.args.order_preview_topic = on, TOPIC
    agent._preview_live, agent._preview_n = "", 0
    return agent


def sent(agent):
    return [json.loads(text) for topic, text in agent.published if topic == TOPIC]


def test_off_nothing_goes_to_the_preview_topic(rva):
    agent = preview_agent(rva, on=False)
    talk(agent, "pick the coke")
    talk(agent, "yes")
    talk(agent, "pick the cola")
    talk(agent, "no")
    assert sent(agent) == []
    assert not any(t == TOPIC for t, _ in agent.published)


def test_an_order_is_previewed_once_and_a_yes_keeps_it(rva):
    agent = preview_agent(rva)
    assert [kind for kind, _ in talk(agent, "pick the coke")] == ["say"]      # the question is asked as before
    first = sent(agent)
    assert len(first) == 1 and first[0]["text"] == "pick the coke" and "cancel" not in first[0]
    talk(agent, "mhm")                       # asked again: the same order, no second preview
    assert len(sent(agent)) == 1
    out = talk(agent, "yes")
    assert ("pass", "pick the coke") in out
    assert len(sent(agent)) == 1             # a yes sends no cancel: the planner side takes the order text
    assert agent._preview_live == ""


def test_a_no_a_new_wording_and_a_stop_cancel_the_preview(rva):
    agent = preview_agent(rva)
    talk(agent, "pick the coke")
    first_id = sent(agent)[0]["id"]
    talk(agent, "no")
    assert sent(agent)[1] == {"id": first_id, "cancel": True, "reason": "rejected"}
    talk(agent, "pick the coke")
    second_id = sent(agent)[2]["id"]
    assert second_id != first_id
    talk(agent, "pick the cola")             # a new order replaces the pending one
    msgs = sent(agent)
    assert msgs[3] == {"id": second_id, "cancel": True, "reason": "replaced"}
    assert msgs[4]["text"] == "pick the cola" and msgs[4]["id"] not in (first_id, second_id)
    talk(agent, "stop")
    assert sent(agent)[5]["cancel"] and sent(agent)[5]["reason"] == "stop"
    assert agent._preview_live == ""


def test_an_order_nobody_answered_is_cancelled_when_it_is_dropped(rva):
    agent = preview_agent(rva)
    talk(agent, "pick the coke")
    agent.now += 200.0                       # past the confirm time: the order is dropped at the next utterance
    talk(agent, "who built you?")
    msgs = sent(agent)
    assert len(msgs) == 2 and msgs[1]["cancel"] and msgs[1]["reason"] == "dropped"


def test_no_preview_while_an_order_runs(rva):
    agent = preview_agent(rva)
    agent._busy = True
    talk(agent, "pick the coke")
    assert sent(agent) == []


def test_the_watch_thread_dropping_an_order_cancels_its_preview_once(rva):
    agent = watch_agent(rva)
    agent.args.order_preview, agent.args.order_preview_topic = True, TOPIC
    agent._preview_live, agent._preview_n = "", 0
    talk(agent, "Pick the pear.")
    first_id = sent(agent)[0]["id"]
    question_spoken(agent, 102.0)
    agent.now = 102.0 + rva.CONFIRM_MAX_S + 1
    agent._watch_tick()                      # no utterance: the drop comes from the watch loop
    assert sent(agent)[1:] == [{"id": first_id, "cancel": True, "reason": "dropped"}]
    agent._watch_tick()
    talk(agent, "who built you?")
    assert len(sent(agent)) == 2             # cancelled once, nothing more


def test_a_yes_that_came_too_late_sends_no_order_and_no_second_cancel(rva):
    agent = preview_agent(rva)
    talk(agent, "Pick the pear.")
    question_spoken(agent, 102.0)
    agent.now = 102.0 + rva.CONFIRM_REPLY_S - 0.01
    real = agent._pending_order
    seen = []

    def look():
        order = real()
        if not seen:
            seen.append(order)
            agent.now += 0.02                # the watch thread drops the order right after the look
            agent._expire_pending()
        return order

    agent._pending_order = look
    agent.out = []
    agent._on_user_text("yes")
    assert ("pass", "Pick the pear") not in agent.out
    assert [m.get("reason") for m in sent(agent)[1:]] == ["dropped"]
    assert agent._preview_live == ""
