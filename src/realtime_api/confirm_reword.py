"""A small, fast language model rewords a spoken order into the robot's confirmation question.

The fixed rules of the voice agent ask "Shall I <order>?" only when they find an action verb at a clause start; any
other sentence ("You are holding the red apple inserted into the box") falls back to "I heard: ... Shall I do that?".
With --reword-confirm the model is asked first for one question that names what the robot will do, in the language
spoken, or NONE when the words hold no action for the robot. Words only: the person still has to say yes, and what
goes to the planner after the yes stays the person's own words. On a timeout, an error, NONE or an answer that is not
one short question, the caller falls back to its fixed rules.
"""

import json
import os
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from typing import Callable, Dict, List, Optional

DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_TIMEOUT_S = 1.5
MAX_WORDS = 30
MAX_CHARS = 200

SYSTEM_PROMPT = """\
You are the voice of Mobipick, a mobile robot with one arm and a gripper. A person spoke to the robot. Before the \
robot acts it asks the person for a yes. Turn the person's words into that one short yes/no question.
Rules:
- Ask about the action the robot would carry out, from the robot's view: "Shall I insert the red apple into the box?".
- English: start with "Shall I". Other languages: the same kind of question in the person's language ({language}).
- Keep the object, table and place names as the person said them; "me" becomes "you", "my" becomes "your".
- "it" or "them" means the thing named before it in the same words; when nothing is named, keep "it".
- Leave out greetings, thanks, filler, swearing and explanations; keep restrictions such as "instead" or "just hold it".
- Several steps: name them all, briefly ("Shall I pick the banana and put it in the box?").
- When the words hold no action for the robot (a remark, a question, an explanation, a broken fragment), answer NONE.
- Answer with the question alone, on one line, or NONE. No quotes, no comment.
Examples:
Pick the relay -> Shall I pick the relay?
You are holding the red apple, insert it into the box -> Shall I insert the red apple into the box?
You are holding the red apple inserted into the box -> Shall I insert the red apple into the box?
Please can you go to table three -> Shall I go to table three?
The red cup. Bring it to me. -> Shall I bring the red cup to you?
I did not give you an order, I just wanted to thank you -> NONE"""

# a question that starts so in each language counts as asking for permission; other languages are not checked
QUESTION_STARTS = {"en": ("shall i ",)}


def parse_answer(answer: str, language: str = "en") -> str:
    """The model's answer as the question to say, or '' (NONE, empty, several lines, too long, no question)."""
    text = (answer or "").strip().strip('"“”«»').strip()
    if not text or "\n" in text or text.rstrip(".").upper() == "NONE":
        return ""
    if len(text) > MAX_CHARS or len(text.split()) > MAX_WORDS or not text.endswith("?"):
        return ""
    starts = QUESTION_STARTS.get(language)
    if starts and not text.lower().startswith(starts):
        return ""
    return text


def build_messages(order: str, language_name: str) -> List[Dict[str, str]]:
    return [{"role": "system", "content": SYSTEM_PROMPT.format(language=language_name)},
            {"role": "user", "content": order.strip()}]


def chat_url(litellm_url: str = "") -> str:
    base = (litellm_url or os.environ.get("LITELLM_BASE_URL", "http://127.0.0.1:4000/v1")).rstrip("/")
    if base.startswith("ws"):
        base = "http" + base[2:]
    if not base.endswith("/v1"):
        base += "/v1"
    return base + "/chat/completions"


def http_chat(url: str, key: str, model: str, timeout_s: float) -> Callable[[List[Dict[str, str]]], str]:
    """A chat call through the LiteLLM proxy (OpenAI chat completions), short and deterministic."""
    def call(messages: List[Dict[str, str]]) -> str:
        body = json.dumps({"model": model, "messages": messages, "max_tokens": 60, "temperature": 0}).encode()
        request = urllib.request.Request(url, data=body, headers={
            "Content-Type": "application/json", "Authorization": f"Bearer {key}"})
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            reply = json.loads(response.read().decode())
        return reply["choices"][0]["message"].get("content") or ""
    return call


class Reworder:
    """Asks the model once per order and language; question() never waits longer than ``timeout_s``."""

    def __init__(self, call: Callable[[List[Dict[str, str]]], str], timeout_s: float = DEFAULT_TIMEOUT_S,
                 log: Callable[[str], None] = lambda line: None) -> None:
        self._call = call
        self.timeout_s = timeout_s
        self._log = log
        self._cache: Dict[tuple, str] = {}
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="reword")

    def cached(self, order: str, language: str) -> Optional[str]:
        """The question asked before for this order ('' when the model gave none), or None when not asked yet."""
        with self._lock:
            return self._cache.get((order, language))

    def question(self, order: str, language: str, language_name: str) -> str:
        """One question that names the action, or '' (the caller then uses its fixed rules)."""
        known = self.cached(order, language)
        if known is not None:
            return known
        future = self._pool.submit(self._call, build_messages(order, language_name))
        try:
            answer = future.result(timeout=self.timeout_s)
        except FutureTimeout:
            self._log(f"reword: no answer within {self.timeout_s:g} s, fixed rules instead")
            answer = ""
        except Exception as exc:  # noqa: BLE001 - any failure of the call means the fixed rules
            self._log(f"reword: call failed ({type(exc).__name__}: {exc}), fixed rules instead")
            answer = ""
        question = parse_answer(answer, language)
        if answer and not question:
            self._log(f"reword: answer not used ({answer.strip()[:80]!r}), fixed rules instead")
        with self._lock:
            self._cache[(order, language)] = question
        return question
