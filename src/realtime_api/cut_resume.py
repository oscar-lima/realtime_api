"""Resume an explanation the robot's own voice was cut off in, when the cut was noise or side talk.

The voice session cuts the robot's speech the moment it hears a loud voice (barge-in), before any transcript exists,
and drops the unsaid rest. In bridge mode (``resume_cut``) it keeps the original text of a cut ``/speak`` item and holds
the say queue; this module then decides, from what the cut turned out to be, whether the whole text is said again or
dropped. Unknown is always a drop (never worse than without the feature):

- RESUME only on an explicit "not meant for me" for every utterance that began since the cut: a transcript that came
  back empty, a transcript the agent's own filters threw away (its own voice, another script or language), or, for
  words passed on to the planner, a ``heard`` line of the runner that carries THAT utterance's id with
  ``reply false`` and ``forward false``, and only when those words were passed on once among all the agent's own goal
  publications in the 120 s before them (``unique``; the runner joins an id line and the goal text by the text, so
  twins could swap verdicts). Ids are matched exactly, never by text.
- DROP on a stop word, on anything the confirm flow or the planner takes (an order, an answer, a question, a reply),
  on a ``heard`` line with an error or a reply or a forward, on a missing transcript (``transcript_wait_s``) or a
  missing ``heard`` line (``verdict_wait_s``), on a reconnect, on a cut older than ``stale_s``, when a voice is still
  open ``open_wait_s`` after the verdict, and on the third cut of the same text.

The class holds no threads: the agent calls ``tick()`` a few times a second.
"""

from __future__ import annotations

import threading
import time
from typing import Callable, Dict, Optional, Sequence, Set

MAX_RESUMES = 2          # a text is said again at most this often, the next cut drops the rest
TRANSCRIPT_WAIT_S = 4.0  # speech_stopped -> transcript; set from the latency log of the last sessions
VERDICT_WAIT_S = 8.0     # passed on -> the runner's heard line
OPEN_WAIT_S = 10.0       # a voice still open after the verdict: never speak over a person
STALE_S = 30.0           # no cut waits longer than this
RESUME_MEMORY_S = 120.0  # the same text asked again after this long starts a new budget

IRRELEVANT = "irrelevant"  # the transcript is empty or the agent's own filters threw it away
DROPS = "drop"             # a stop word, the confirm flow or anything else that is meant for the robot
PASSED = "passed"          # passed on to the planner: the heard lines decide


class CutInfo:
    """What the voice session knows about a cut: the original text, why, how far it had played."""

    def __init__(self, cut_id: int, text: str, reason: str, played_ms: int, speech_open: bool) -> None:
        self.cut_id, self.text, self.reason = cut_id, text, reason
        self.played_ms, self.speech_open = played_ms, speech_open


class _Pending:
    def __init__(self, info: CutInfo, now: float, skip: int) -> None:
        self.info = info
        self.started = now
        self.awaiting = 1          # the utterance that caused the cut: one transcript to come
        self.skip = skip           # transcripts of utterances that ended before the cut: not counted
        self.open = info.speech_open
        self.last_event = now
        self.ids: Set[str] = set()  # utterance ids passed on since the cut, each still waiting for its verdict
        self.ids_since = 0.0
        self.ready_since: Optional[float] = None


class CutResume:
    def __init__(self, voice, clock: Callable[[], float] = time.monotonic, log: Callable[[str], None] = print,
                 on_resume: Optional[Callable[[str], None]] = None, transcript_wait_s: float = TRANSCRIPT_WAIT_S,
                 verdict_wait_s: float = VERDICT_WAIT_S, open_wait_s: float = OPEN_WAIT_S,
                 stale_s: float = STALE_S, max_resumes: int = MAX_RESUMES,
                 unique: Optional[Callable[[str], bool]] = None) -> None:
        self.voice = voice
        self._clock, self._log, self._on_resume = clock, log, on_resume
        self._unique = unique   # uid -> were these words passed on once only (the agent's own goal history)?
        self.transcript_wait_s, self.verdict_wait_s = transcript_wait_s, verdict_wait_s
        self.open_wait_s, self.stale_s, self.max_resumes = open_wait_s, stale_s, max_resumes
        self._lock = threading.RLock()
        self._cut: Optional[_Pending] = None
        self._resumes: Dict[str, "tuple[int, float]"] = {}   # text -> (resumes so far, when last)
        self._unanswered: list = []   # when each utterance ended whose transcript is still to come (recent ones only)
        self._early: Dict[str, tuple] = {}  # heard lines for ids not yet waited for (the line can beat the transcript)

    @property
    def pending(self) -> bool:
        return self._cut is not None

    # ------------------------------------------------------------ events

    def on_cut(self, info: CutInfo) -> None:
        with self._lock:
            if self._cut is not None:
                self._finish("drop", "new cut", rule="new cut cancels the old one")
            if self._resumed(info.text) >= self.max_resumes:
                self._cut = _Pending(info, self._clock(), 0)
                self._finish("drop", "cut again after %d resumes" % self.max_resumes, rule="budget")
                return
            self._prune()
            # transcripts of utterances that ended before the cut are not the cut's own; the utterance that caused it
            # has ended too when no voice is open
            skip = max(0, len(self._unanswered) - (0 if info.speech_open else 1))
            self._cut = _Pending(info, self._clock(), skip)
            self._log(f"  ~  cut #{info.cut_id}: {info.reason or 'voice'} after {info.played_ms} ms, waiting for what it was")

    def speech_started(self) -> None:
        with self._lock:
            cut = self._cut
            if cut is not None and not cut.open:
                cut.awaiting += 1
                cut.open = True

    def speech_stopped(self) -> None:
        with self._lock:
            self._unanswered.append(self._clock())
            cut = self._cut
            if cut is not None:
                cut.open = False
                cut.last_event = self._clock()
                self._evaluate()

    def transcript(self, outcome: str, uids: Sequence[str] = ()) -> None:
        """The agent's verdict on one transcript: IRRELEVANT, DROPS or PASSED (with the utterance ids it passed on)."""
        with self._lock:
            self._prune()
            if self._unanswered:
                self._unanswered.pop(0)
            cut = self._cut
            if cut is None:
                return
            if outcome == DROPS:
                self._finish("drop", "meant for the robot", rule="stop, order, answer or confirm flow")
                return
            if cut.skip > 0:
                cut.skip -= 1   # the transcript of an utterance that ended before the cut
            else:
                cut.awaiting = max(0, cut.awaiting - 1)
            if outcome == PASSED:
                for uid in uids:
                    cut.ids.add(uid)
                cut.ids_since = self._clock()
                for uid in list(uids):
                    if uid in self._early and self._cut is cut:
                        self.heard(uid, *self._early.pop(uid))
            cut.last_event = self._clock()
            self._evaluate()

    def heard(self, uid: str, reply: bool, forward: bool, error: bool = False) -> None:
        """A line of the runner: what it did with the utterance ``uid``. Lines for ids not waited for are ignored."""
        with self._lock:
            cut = self._cut
            if cut is None or uid not in cut.ids:
                self._early[uid] = (reply, forward, error)
                if len(self._early) > 20:
                    self._early.pop(next(iter(self._early)))
                return
            if error or reply or forward:
                self._finish("drop", "the runner took " + uid, rule="meaningful verdict")
                return
            if self._unique is not None and not self._unique(uid):
                # the runner joins an id line and the goal text by the text alone: with the same words passed on
                # twice a verdict may belong to the other one, so only the agent's own knowledge can decide
                self._finish("drop", "the same words were passed on twice within 120 s", rule="unique words")
                return
            cut.ids.discard(uid)
            self._evaluate()

    def connection_lost(self) -> None:
        self.drop("session reconnect")

    def drop(self, why: str) -> None:
        with self._lock:
            if self._cut is not None:
                self._finish("drop", "unknown: " + why, rule="unknown")

    def tick(self) -> None:
        with self._lock:
            cut = self._cut
            if cut is None:
                return
            now = self._clock()
            if now - cut.started > self.stale_s:
                self._finish("drop", "unknown: stale", rule="stale")
            elif cut.awaiting > 0 and not cut.open and now - cut.last_event > self.transcript_wait_s:
                self._finish("drop", "unknown: no transcript", rule="unknown")
            elif cut.ids and now - cut.ids_since > self.verdict_wait_s:
                self._finish("drop", "unknown: no verdict of the runner", rule="unknown")
            elif cut.ready_since is not None and now - cut.ready_since > self.open_wait_s:
                self._finish("drop", "a voice is still open", rule="never speak over a person")

    # ------------------------------------------------------------ decision

    def _evaluate(self) -> None:
        cut = self._cut
        if cut is None or cut.awaiting > 0 or cut.ids:
            return
        if cut.open:
            if cut.ready_since is None:
                cut.ready_since = self._clock()
            return
        self._finish("resume", "explicitly not meant for the robot", rule="irrelevant")

    def _finish(self, verdict: str, why: str, rule: str) -> None:
        cut, self._cut = self._cut, None
        if cut is None:
            return
        wait_ms = int((self._clock() - cut.started) * 1000)
        text = cut.info.text
        self._log(f"  ~  cut #{cut.info.cut_id}: {verdict} ({why}; rule: {rule}), played {cut.info.played_ms} ms, "
                  f"waited {wait_ms} ms")
        if verdict == "resume":
            self._resumes[text] = (self._resumed(text) + 1, self._clock())
            if len(self._resumes) > 20:
                self._resumes.pop(next(iter(self._resumes)))
            self.voice.release_cut(text)
            if self._on_resume is not None:
                self._on_resume(text)
        else:
            self._resumes.pop(text, None)   # the rest is gone: the same text asked later starts a new budget
            self.voice.release_cut(None)

    def _prune(self) -> None:
        """An utterance whose transcript never came (noise) must not shift the count for ever."""
        limit = self._clock() - 2 * self.transcript_wait_s
        self._unanswered = [t for t in self._unanswered if t >= limit]

    def _resumed(self, text: str) -> int:
        count, when = self._resumes.get(text, (0, 0.0))
        if count and self._clock() - when > RESUME_MEMORY_S:
            self._resumes.pop(text, None)
            return 0
        return count
