# realtime_api

Talk to Mobipick through the OpenAI Realtime API (speech in, speech out),
routed through LiteLLM. Its main job is to stop the robot's own voice from
getting back into the microphone. Without that, the Realtime API hears the
robot, takes it for the user, and interrupts itself or answers itself.

Two ways to use it:

- **Mobipick voice agent** (`scripts/realtime_voice_agent`): an optional
  speech front end of the mobipick_gpt agents. Everything you say goes to
  `/recognized_speech` and whatever the agents say on `/speak` is spoken in
  the realtime voice. Tested live in simulation: you talk and the robot moves.
- **Standalone demo** (`scripts/realtime_voice_demo`): a conversation without
  ROS, a typed-chat check of the API route, and an echo test that needs no
  API at all.

## How the echo is removed

One process plays the robot's voice and also captures the microphone, so it
knows exactly which samples went to the speaker and when.

```
Realtime API audio (24 kHz) ─► playback queue ─► OutputStream ─► speaker
                                                     │ DAC timestamp
                                                     ▼
                                        ReferenceTimeline (16 kHz)
                                                     │ read(t − echo_delay + lead)
microphone ─► InputStream ─(ADC timestamp t)─► AEC(mic, reference) ─► EchoGate ─► Realtime API
```

1. **Timestamp alignment.** Every speaker sample is stored with its DAC time
   and every mic frame gets its ADC time. The mic and speaker can be different
   USB devices (ALU1 mic, Pebble speaker).
2. **Echo delay.** Device-reported latencies are often wrong (PipeWire was
   30–35 ms off), so the real echo delay is measured and cached per mic and
   speaker pair in `~/.cache/realtime_api/echo_delay.json`. A background
   GCC-PHAT tracker checks it during robot speech, corrects drift, and the
   corrected value is saved on exit. `--calibrate` measures it at startup
   with a few short noise bursts instead; it is rarely needed.
3. **Acoustic echo canceller** (`--aec`):
   - `webrtc`: WebRTC AEC3 via `livekit` (`pip install livekit`, Python ≥ 3.9). Best.
   - `speex`: SpeexDSP through ctypes on `libspeexdsp.so.1`. Already in the
     Mobipick Noetic image, works on Python 3.8.
   - `nlms`: a pure numpy frequency-domain NLMS with two-path double-talk
     handling and residual echo suppression. Always available.
   - `auto` (the default) picks the first one that loads.
4. **Echo gate** (`--gate`):
   - `smart` (default): while the robot talks, a frame is forwarded only if
     it is clearly louder, relative to what the speaker is playing, than the
     residual echo learned so far. That means a person is talking over the
     robot, which is barge-in. Otherwise the gate sends silence. When it opens,
   the 300 ms before are sent too, so the first syllable is not cut.
   - `half`: mute the mic while the robot talks.
   - `full`: trust the AEC completely.
5. **Barge-in** (`--barge-in`). When the server VAD reports speech while the
   robot talks:
   - `loud` (default): playback stops only if the voice is clearly above the
     room: its loudest 200 ms at least `--barge-in-margin-db` (15 dB) above
     the median level of the last 30 s. That is the person at the
     microphone, not talk further away in a crowded room (the SAB demo had 17
     barge-ins, most from the room). In a quiet room every voice is far above
     the floor, so it acts like `any`. The log line "speech over the robot:
     N dB above the room" shows the measured value for tuning.
   - `any`: every detected voice stops the robot (the behaviour before #190).
   - `stop`: only a stop word stops it.
   A stop word ("stop", "cancel", "stopp", "para", ...) stops the robot's
   speech in every mode once its transcript arrives. In agent mode the
   assistant message is truncated to what was actually played.

### Measured on real hardware

Setup: a Pebble V3 speaker (the robot's model) and a laptop's built-in mic,
with a loud fan in the room. Each run plays 12.6 s of Piper robot speech with
the gate in smart mode (`realtime_voice_demo --echo-test`). The ranges come
from 3–6 runs per backend with the final code. The room and the mic will
change these numbers, so run the same test on the robot.

| backend | echo removed (ERLE) | robot-speech frames sent to API |
|---------|--------------------:|---------------------------------:|
| webrtc  | 26–47 dB | 0 % in 5 of 6 runs, 9 % once |
| speex   | 14–30 dB | 0–10 % |
| nlms    | 12–30 dB | 6–21 % |
| none    | 0 dB     | 8 % (the smart gate alone), 98 % with no gate |

Speex and NLMS need about 3 s of robot speech to converge. After that they
stay converged for the whole session.

What leaks through with WebRTC is around −70 dBFS, well below anything
server VAD should react to. That has not been checked against the real API
yet (see Status above). If the robot still interrupts itself, use
`--gate half`: nothing is sent while the robot talks, at the cost of
barge-in.

This table shows how much user speech gets through while the robot talks.
The recording was replayed with a user voice mixed in digitally, the
cancellers were already converged, and the gate used its final defaults:

| backend | echo frames leaked | user as loud as echo | user −6 dB | user −12 dB |
|---------|------:|------:|------:|------:|
| webrtc  | 0.9 % | 93 % | 62 % | 41 % |
| speex   | 6.9 % | 98 % | 95 % | 94 % |
| nlms    | 0.9 % | 98 % | 97 % | 89 % |

WebRTC removes the most echo, but it also turns down a user who speaks
much more quietly than the robot.

PipeWire's system-wide `module-echo-cancel` (`aec_method=webrtc`, PipeWire
1.0.5) removed only about 8 dB in the same setup. The robot's voice should
therefore be played through this engine and not through `aplay` or a second
process.

## Install

On the host (Ubuntu 24.04, Python 3.12), once:

```bash
cd ~/ros1_ws/amenable_ws/src/realtime_api
scripts/install_host.sh        # .venv with numpy scipy sounddevice websocket-client livekit roslibpy
sudo apt install libportaudio2 libspeexdsp1   # only if the script reports them missing
```

All three echo cancellers work there. In the Noetic container (Python 3.8),
`pip3 install sounddevice roslibpy` is enough; Speex and NLMS work there,
WebRTC does not.

## Mobipick voice agent

In the Mobipick Labs GUI, choose the voice in the `voice_agent` dropdown
(`off` is the classic text workflow, `cedar` is the default robot voice,
`echo` the alternative) and press Auto Launch, or press **Voice Agent** once
GPT Robot Demo and LiteLLM are running. By hand:

```bash
scripts/run_voice_agent.sh                       # cedar, laptop mic and speaker
scripts/run_voice_agent.sh --voice echo --input ALU1 --output Pebble
scripts/voice_sampler                            # hear cedar and echo
```

`run_voice_agent.sh` uses the venv, the LiteLLM master key and LiteLLM on
:4000 (`gpt-realtime-2.1-mini`, or `--model gpt-realtime-2.1`). It finds
GPT Robot Demo's rosbridge on the `mobipick` Docker network by itself and
waits up to 30 s for it.

| topic | type | direction |
|---|---|---|
| `/recognized_speech` | String | out: your utterances (requests, events, answers) |
| `/speak`, `/realtime/say` | String | in: spoken verbatim in the realtime voice |
| `/mobipick_gpt/gpt_debug` | String | in: action progress, silent context ("what are you doing?") |
| `/mobipick_gpt/busy` | Bool | in: an order runs, utterances go to it as events |
| `/realtime/talk` | Bool | in: `--push-to-talk` only: true opens the mic, false closes it |
| `/realtime/is_speaking` | Bool | out: robot voice audible (mobipick_gpt `listen` waits for it) |
| `/realtime/mic_ok` | Bool | out: false while the mic delivers only digital silence (muted); on change and every 10 s |
| `/realtime/user_transcript`, `/realtime/robot_transcript` | String | out: transcripts |

Two modes (`--mode`, or `REALTIME_MODE`):

- **bridge** (default): a pure speech bridge. For a command (an utterance
  with an action verb: pick, place, bring, go, ...) the robot reads the order
  back as a short question, from its first sentence with a verb and without
  a lead-in ("thank you very much. Now pick the Pringles" is asked as "Pick
  the Pringles?"); after a yes the whole utterance goes verbatim to
  `/recognized_speech`, and the mobipick_gpt router, chatbot and planner
  decide what to do and what to say. A no drops it, "no, pick the sugar box"
  asks about the correction. Other talk in between (a crowded room) does not
  drop it: the order waits until the person had 15 s of quiet after the
  robot's last sentence, at most 60 s. A stray word or a yes heard in another
  script ("いや") makes the robot ask once more; after that such words are
  ignored. A lone "it", "is" or "that" is neither a yes nor a request.
  Chat, questions and answers ("who built you?", "table 2", "yes") and
  "stop" or "cancel" go out at once. The language follows the person: the
  transcription detects it (`--language` pins one), and the robot says every
  sentence in the language the person last spoke, translating the agents'
  English when needed. English, Spanish and German are supported and can be
  mixed freely: commands are recognized by their verbs in all three
  (pick/coge/nimm, ...), the question is asked in the person's language, and
  yes/sí/ja or no/nein answer it. The confirmation keeps words that the
  transcription invents from fan or room noise away from the robot;
  `--no-confirm` (or `REALTIME_CONFIRM=0`) passes utterances on directly.
  The realtime model never replies on its own (`create_response: false`, and
  any response the agent did not request is cancelled); it only speaks
  `/speak` and `/realtime/say`, out of band so it cannot drift into answering
  the person. Transcription uses `gpt-4o-transcribe` (`--transcription-model`)
  without a prompt: an English word list turned short Spanish and German
  answers into listed objects ("sí" became "soup"). `--transcription-hint`
  sets one. Command verbs are matched as stems, so conjugated and separable
  forms count (agarraras, herbringen). A single word is confirmed like a
  command unless it answers a question the agents just asked.
- **agent**: the realtime model is Mobipick's persona
  (`mobipick_gpt/config/prompts/realtime_voice.txt`, with the static facts of
  `chatbot.txt` filled in by `src/realtime_api/mobipick_prompt.py`). It
  answers small talk itself, speaks in the first person, and calls its only
  tool, `execute`, for orders and live-state questions.

In both modes, while an order runs every utterance also reaches that order as
an event: mobipick_api buffers `/recognized_speech`, and the planner reads it
with `check_for_events()` (a "cancel", "stop" or new information) or takes it
as the answer to its question in `listen()`. Noise transcribed as filler or
non-Latin text, a leaked transcription hint and the robot's own recent
sentences are dropped (an echo repeats the robot's words in its order, so an
answer that reuses them, "Pick the Pringles." to "... should I pick them
up?", is kept). Turn detection is semantic VAD with `high` eagerness (answers about 2 s
after you stop, may cut in at a pause; `low` waits for complete
sentences but took ~9 s for "Hi Mobipick"); it has no pre-roll setting (server VAD keeps
300 ms before the speech).

**Push-to-talk** (`--push-to-talk`, `REALTIME_PUSH_TO_TALK=1`, or
`voice_push_to_talk:=on` for `run_voice_agent.sh`; default off): during a
public demo only the operator is heard. The mic is sent only after true
arrives on `/realtime/talk`, until false or `--talk-timeout` (15 s); the
300 ms before the switch go out too. `scripts/push_to_talk` is a keyboard
switch for a terminal on the host (Enter opens, Enter closes), or
`rostopic pub -1 /realtime/talk std_msgs/Bool true`. The ALU1's own mute
button does the same without software, but speech started before unmuting
is lost, and the dead-mic warning below reports every muted stretch.

**Muted microphone** (#189). A live mic always carries some noise; the ALU1
with its mute button on delivers exact zeros, and the agent used to look
healthy while it heard nothing. After `--dead-mic-s` (5 s, 0 turns it off)
of nothing but zeros, or no audio at all, the agent prints "WARNING: the
microphone delivers no sound ..." in its log tab, publishes false on
`/realtime/mic_ok` and says "My microphone is muted or not delivering sound,
so I cannot hear you." (at most every 5 min; `--no-dead-mic-say` or
`REALTIME_DEAD_MIC_SAY=0` keeps it silent, e.g. when the mute button is used
on purpose). "the microphone delivers sound again" and true follow when it
comes back.

**Session limit** (#186). The Realtime API ends every session after 60
minutes (`session_expired`, close 1001). The agent then opens a new session
with the same configuration at once and keeps the audio engine, the ROS
topics, the language and any sentence still to be said; it logs "realtime
session ended (session_expired): opening a new one" and "new realtime
session ready". A network drop is handled the same way. After
`--reconnect-tries` (5, env `REALTIME_RECONNECT_TRIES`; waits 0, 2, 5, 10,
30 s) failed tries it exits; `--reconnect-tries 0` exits at once as before.
In agent mode the model's conversation history starts afresh. A session that stays
open but sends nothing any more (#25) is probed after `--silence-watchdog` (60 s,
`REALTIME_SILENCE_WATCHDOG_S`, 0 = off) without a server event: the session config is sent
again, and without an answer within 15 s the socket is closed and a new session opened the
same way.

**Robot speaker** (`scripts/robot_speaker.sh`, GUI button "Robot Speaker",
real robot only: `route:=on`). The voice goes to a laptop null sink
`mobipick_robot` whose monitor is streamed with `parec | ssh robot pacat`
into the robot's USB speaker. It needs `pactl` and `parec` on the laptop and
`pacat` on the robot (`sudo apt install pulseaudio-utils`) and exits at once
with that install hint when one is missing. A dead pipe is restarted: at once
when it had run for 10 s or more, otherwise after 2, 4, 8, 16, 30 s, and after
8 failed starts in a row the script gives up with an error. After a network drop
the robot-side pacat of the old pipe can keep running (its ssh is gone, it
never gets EOF), and on 2026-09-28 the robot stayed silent next to the new
one (#187). `clean:=on` (or `ROBOT_SPEAKER_CLEAN=1`, default off until tested
on the robot) tags the robot-side pacat, kills this script's earlier ones
before each start and on stop, and logs 3 s after a start whether exactly one
plays. Manual fix without it: stop the button, `pkill -x pacat` on the robot,
start the button.

## Standalone demo

### 1. Check the echo cancellation (no API, no cost)

```bash
scripts/realtime_voice_demo --list-devices
scripts/realtime_voice_demo --echo-test --input ALU1 --output Pebble
```

This plays a robot sentence and reports how much echo was removed and how
many frames would have reached the API. The target is close to 0 %. To
compare all backends on the same recording and check barge-in, run:

```bash
scripts/aec_loopback_test --input ALU1 --output Pebble --save-dir /tmp/aec_test
scripts/aec_loopback_test --replay /tmp/aec_test --near-db -6    # re-analyse, user 6 dB quieter than echo
```

If it warns that the echo is barely above the room noise, raise the speaker
volume or pass `--output-gain`.

### 2. LiteLLM

The main Mobipick proxy (GUI button LiteLLM, port 4000) already serves
`gpt-realtime-2.1-mini` and `gpt-realtime-2.1`. For a standalone proxy with
only these aliases, run `scripts/run_litellm_realtime.sh` (port 4001,
`config/litellm_realtime.yaml`) and add `--litellm-url http://127.0.0.1:4001/v1`.

### 3. Talk

```bash
scripts/realtime_voice_demo --text                                   # typed chat, checks the route
scripts/realtime_voice_demo --input ALU1 --output Pebble --meter
```

Useful flags (demo and voice agent):

- `--voice cedar|echo`
- `--aec webrtc|speex|nlms|none` and `--gate smart|half|full`
- `--vad semantic_vad|server_vad` and `--vad-eagerness low|medium|high|auto`
- `--model gpt-realtime-2.1` for the full model (default `gpt-realtime-2.1-mini`)
- `--backend openai` to skip LiteLLM
- `--language en` pins the transcript language (default: auto-detect, so the person can switch)
- `--debug-dir DIR` saves `mic.wav`, `reference.wav`, `aec_out.wav` and
  `sent.wav` on exit. `sent.wav` is exactly what the API heard.
- `--meter` prints mic, AEC and reference levels, ERLE, gate state and the
  echo lag every 2 s.

The session asks the API for `far_field` input noise reduction and
`gpt-4o-mini-transcribe` user transcripts. Semantic VAD with
`interrupt_response` (only with `--barge-in any`) handles turn-taking.
Barge-in stops playback and truncates the answer to what was actually heard.

## Tests

```bash
python3 -m pytest          # 69 tests, no audio hardware or network needed
```

The tests simulate a reverberant room with real Piper speech
(`test/data/*.wav`) and fake the websocket. They pass on Python 3.12 (host)
and Python 3.8 (Mobipick Noetic image).

## Layout

```
src/realtime_api/
  echo_cancel.py      AEC backends (webrtc/speex/nlms), GCC-PHAT delay estimate, ERLE
  duplex_audio.py     DuplexAudioEngine, ReferenceTimeline, ClockTracker, PlaybackQueue, EchoGate, MicWatch
  realtime_client.py  websocket-client Realtime API client (GA + beta events), LiteLLM/OpenAI endpoints
  voice_session.py    glue: mic -> API, API audio -> speaker, barge-in, tool calls, say() and note()
  ros_bridge.py       std_msgs String/Bool topics over rosbridge (roslibpy)
  mobipick_prompt.py  voice prompt with the mobipick_gpt chatbot facts filled in
  app.py              shared command line, engine setup, echo delay cache
  audio_utils.py      resampling, framing, wav io
scripts/
  realtime_voice_agent    Mobipick voice agent (ROS over rosbridge)
  run_voice_agent.sh      host launcher used by the GUI button (venv, keys, rosbridge discovery)
  robot_speaker.sh        voice to the real robot's USB speaker (GUI button Robot Speaker)
  install_host.sh         one-time host venv
  voice_sampler           hear the robot voices
  push_to_talk            keyboard switch for --push-to-talk (/realtime/talk)
  realtime_voice_demo     standalone demo (voice / --text / --echo-test)
  aec_loopback_test       hardware AEC benchmark across backends
  run_litellm_realtime.sh standalone LiteLLM proxy with the realtime aliases
config/litellm_realtime.yaml
```

## Notes

- **Other voices on the same speaker.** Audio played by another process
  (for example `piper_tts_node` through `aplay`) is not in the canceller's
  reference. Send it through `/realtime/say` or `DuplexAudioEngine.play()`
  instead. As a fallback, `engine.set_external_speaking(True)` treats that
  time like `half` mode.
- **WebRTC in the robot container.** livekit needs Python ≥ 3.9. Run the
  voice agent on the host or in a small 22.04+ container next to the Noetic
  one, or use `--aec speex` or `--aec nlms` inside Noetic.
- **While an order runs**, mobipick_gpt starts no new workflow; your words
  reach the running order as events, so "cancel" works when the planner
  checks for events between actions.

## Acknowledgement, fast greeting, reworded questions and pass-through (bridge mode, all off by default)

- `--ack always|questions` (env `REALTIME_ACK`): when an utterance is passed on, the robot says at once "Mm-hm, let
  me think." / "One moment." / "Let me see." (rotating, in the person's language) while the agents think; never a phrase
  that claims the robot understood (it is said before any agent has read the words). Not for an
  order that is read back (that question is the reaction), not after a yes ("Okay."), not for a stop, not while the
  robot is speaking. `questions` keeps room talk silent.
- `--fast-greeting` (env `REALTIME_FAST_GREETING=1`, GUI `voice_fast_greeting:=true`): a bare greeting or the
  robot's name alone ("Hi Mobipick", "Hello", "Mobipick") is answered at once with a fixed sentence ("Hello, I am
  Mobipick. How can I help you?" / "Hi, I'm listening.", in the person's language) and is not passed on: no
  acknowledgement, no planner reply about two seconds later. Not while an order runs, not while an order waits for a
  yes; a greeting with more words ("Hi Mobipick, who built you?") goes on as before. While the name hint
  (`--transcription-hint`) is sent, the name alone is dropped instead: the transcription model writes its hint back
  for speech it is unsure of ("How are you?" heard as "Mobipick."), so only a greeting word with it counts.
- `--reword-confirm` (env `REALTIME_REWORD_CONFIRM=1`, GUI `voice_reword_confirm:=true`): before an order is asked
  back, a small fast model (`--reword-model`, default `gemini-3.5-flash-lite` through LiteLLM) rewords it into one
  question that names what the robot will do, in the language spoken: "You are holding the red apple inserted into the
  box" -> "Shall I insert the red apple into the box?". It waits at most `--reword-timeout` (1.5 s); on a timeout, an
  error, NONE (no action in the words) or an answer that is not one short question, the fixed rules ask as before. Asked
  again, the same question comes without a second call. Words only: the yes is still needed, and what goes to the
  planner after the yes stays the person's own words. Code: `src/realtime_api/confirm_reword.py`; real orders for an
  evaluation: `test/data/confirm_reword_orders.json`.
- Cut explanations are said again (bridge mode, always on; the switch and its GUI option were removed after the
  real-robot check): when noise or people talking to each other cut the robot off in an explanation (a `/speak` or
  `/realtime/say` text), the whole text is said again once the cut proves harmless. The say queue waits meanwhile, so
  nothing is spoken over the interrupter. Resume needs an explicit "not meant for me" for every utterance since the cut:
  an empty transcript, a transcript the agent's own filters throw away (its own voice, another script or language), or,
  for words passed on to the planner, the runner's `heard` line on `/mobipick_gpt/gpt_debug` with that utterance's id
  and `reply` and `forward` false (every passed-on utterance then gets an id line on `--utterance-topic`, also without
  `--passthrough`). Everything else drops the rest: a stop word, an order, an answer, a question, a missing transcript
  (4 s) or runner line (8 s), a reconnect, a cut older than 30 s, a voice still open 10 s after the verdict, the third
  cut of the same text, and words the agent passed on twice (any own goal publication with the same words, composed
  requests too) within 120 s before the verdict: the runner joins the id line and the text by the text, so twins could
  swap verdicts. A trial of a speech nicety, not an identity guarantee: a source the agent does not know (typed text,
  another voice process, a late delivery) that sends the same words within 10 s of the id line can take the id; the
  worst effect is that an explanation is said once more. Bridge mode only.
- `--passthrough static_chat` (env `REALTIME_PASSTHROUGH`): the realtime model answers small talk and questions about
  the robot itself, from the static facts of `chatbot.txt`, instead of the chatbot. The router decides and
  publishes a verdict; the voice agent publishes each passed-on utterance and takes the verdict:
  - `/realtime/utterance` (voice agent -> router): JSON `{"id": "<tag>-<n>", "text": "..."}`, only with the flag on.
  - `/mobipick_gpt/route` (router -> voice agent, `--route-topic`): JSON `{"id": "...", "verdict":
    "chat_static" | "chat_live" | "task"}`. Only `chat_static` is acted on; stale (older than 10 s or not the latest
    utterance), used, or while an order runs: dropped.
  - `/realtime/route_ack` (voice agent -> router, `--route-ack-topic`): JSON `{"id": "...", "taking": true}` when the
    voice agent answers. The chatbot must stay silent only after this ack; without it (voice agent down, verdict
    dropped, about 3 s) the chatbot answers as before.
