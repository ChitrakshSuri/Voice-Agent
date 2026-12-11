# AUDÉ — a voice and text AI assistant that represents Chitraksh Suri

AUDÉ answers questions about Chitraksh's work, projects and skills, by **voice** or by **text**, using only
information he has approved for public use. It is a real-time pipeline built from scratch: no Vapi, Pipecat or LiveKit.

| Home | Text chat |
|---|---|
| ![Home](docs/screenshots/home.png) | ![Text chat](docs/screenshots/chat.png) |

| Voice call | Voice on mobile |
|---|---|
| ![Voice call](docs/screenshots/voice.png) | <img src="docs/screenshots/voice-mobile.png" width="260" alt="Voice on mobile"> |

## What it does

- **Voice**: mic → Silero VAD → Deepgram streaming STT → Claude → sentence chunker → Smallest AI streaming TTS. Barge-in: speaking over it stops the audio at once.
- **Text**: streaming answers over SSE with sources, markdown, and a Stop button that cancels the model.
- **Three modes**: Quick (Haiku), Balanced (Sonnet), Deep Think (Opus), run by a LangGraph agent with a `search_knowledge` tool.
- **Personal knowledge engine**: hybrid retrieval (pgvector cosine + Postgres full-text, fused with RRF). Only chunks that are both **public and verified** are ever retrievable.
- **Guard rails**: per-IP daily voice quota, session length cap, global spend budget, origin allow-list, admin and debug endpoints closed at the public edge.
- **Embeddable**: a floating widget (`/widget.js`) loads the compact `/embed` page in an iframe.

## Architecture

```
Browser (client/: plain HTML, CSS, ES modules)
   ├─ /chat  ── POST /api/knowledge/ask/stream (SSE) ─┐
   └─ /voice ── WebSocket /ws ── Session ─────────────┤
                 VAD → Deepgram → chunker → Smallest AI TTS
                                                      ▼
                          LangGraph agent (Claude) ⇄ search_knowledge
                                                      ▼
                          Postgres + pgvector (knowledge_chunks)
```

Streaming internals, event protocol and measurements: [docs/STREAMING.md](docs/STREAMING.md).
Deployment: [docs/DEPLOY.md](docs/DEPLOY.md).

## Quick start

```bash
cp .env.example .env          # add DEEPGRAM_API_KEY, ANTHROPIC_API_KEY, SMALLEST_API_KEY, ...
docker compose up --build     # web: http://localhost:3000   api: http://localhost:8001
docker compose run --rm app pytest -q
```

Routes: `/` home, `/chat` text, `/voice` call, `/embed` widget page, `/health`.

---

# Build notes by phase

A real-time voice agent built from scratch (no Vapi / Pipecat / LiveKit Agents).
Target pipeline: mic -> VAD -> streaming STT -> LLM -> sentence chunker -> streaming TTS -> speaker.

## Phase 1: Project skeleton + WebSocket echo

What exists: FastAPI app, `GET /health`, `WS /ws` (binary frames echoed back),
app-level ping/pong heartbeat, idle timeout, per-session JSON logs. No AI yet.

Protocol: binary WebSocket frames are always raw audio; text frames are always JSON
control messages (`ping`, `pong`, `state`, `transcript`, `clear_audio`), see `app/protocol.py`.

### Run (Docker)

```bash
cp .env.example .env              # keys not needed yet
docker compose up --build         # backend API only: http://localhost:8001   web app (nginx): http://localhost:3000
```

(Host port 8001 maps to container port 8000; override with `HOST_PORT=9000 docker compose up`.)

### Verify

```bash
curl localhost:8001/health                      # {"status":"ok"}
docker compose run --rm app pytest -q           # 9 tests should pass
docker compose logs -f app                      # JSON logs
docker compose down                             # stop
```

Settings (`.env`): `LOG_LEVEL`, `WS_IDLE_TIMEOUT_S` (default 30; idle connections are closed with code 4408).

## Phase 2: Browser client

Plain HTML + JS, no framework, served by the `web` container. Open <http://localhost:3000>.

- `client/audio-worklet.js` + `client/resampler.js`: mic audio -> 16 kHz mono PCM16, 20 ms (640 byte) frames, windowed-sinc resampling (no sample dropping).
- `client/player.js`: gapless PCM16 playback via scheduled `AudioBufferSource` nodes; configurable sample rate; `flush()` for barge-in.
- `client/app.js`: WebSocket with 10 s app-level ping/pong (RTT shown), exponential-backoff reconnect, transcript panel, mic meter, "Hear echo" toggle (off by default; use headphones when on).

### Test

```bash
docker compose up --build
docker compose exec app pytest -q          # 15 tests
node --test tests/js/resampler.test.mjs    # optional, needs Node 22+ on your machine
```

Then in the browser: click Start, allow the mic, speak. Connection should say "Connected", RTT a few ms, the meter should move, and "frames sent" should climb about 50 per second.

## Phase 3: Voice activity detection (Silero, CPU)

**Chosen approach:** Silero VAD **v6.3** (MIT) ONNX model run with **onnxruntime 1.32 (CPU) + numpy**, no PyTorch. The official `silero-vad` pip package needs `torch`; we only need the 2.2 MB `.onnx` file and its documented I/O (see `app/pipeline/vad_model.py`). The model is downloaded **at Docker build time**, pinned to the release tag and verified by SHA-256 (`scripts/download_model.py`), so the container starts fast and works offline.

**Pipeline per session:** audio queue -> `Reframer` (20 ms frames -> 512-sample chunks) -> `SileroVadStream` (per-session recurrent state) -> `VadStateMachine` (hysteresis; `speech_start`, `barge_in`, `speech_end`) -> browser `{"type":"vad","speaking":bool}`. `PreRollBuffer` keeps the last 300 ms so the first word is never clipped.

**Inline vs thread:** measured in the container, 1 thread: p50 0.34 ms, p95 0.45 ms, max 1.1 ms per 32 ms chunk (about 1% of a core per session; ~1.5 ms mean while Chrome ran on the same machine). A thread hop costs about as much as the work and adds jitter, so inference runs inline, inside its own cancellable task (never in the socket receive loop). A warning is logged if a chunk exceeds `VAD_SLOW_INFERENCE_MS`; set `VAD_INFERENCE_IN_THREAD=true` if you ever serve many sessions per process.

**Settings (.env):** `VAD_ACTIVATION_THRESHOLD` 0.5, `VAD_DEACTIVATION_THRESHOLD` 0.35, `VAD_MIN_SPEECH_MS` 150, `VAD_MIN_SILENCE_MS` 500, `VAD_BARGE_IN_MIN_SPEECH_MS` 200, `VAD_PREROLL_MS` 300, `VAD_ENABLED`.

### Test

```bash
docker compose up --build
docker compose run --rm app pytest -q -rs            # model tests need the image's model file
docker compose run --rm app pytest -q -s tests/test_vad_wav.py   # prints detected segments
```

Browser: open <http://localhost:8001>, Start, talk. The pill next to the meter flips Silent/Speaking about 150-200 ms after you start, and back about half a second after you stop. Logs: `speech_start`, `barge_in_speech`, `speech_end` (with `onset_ms`, `utterance_ms`), and `vad_stats` on disconnect.

`tests/fixtures/speech_test.wav` is a personal recording and is git-ignored. For the ground-truth check, add `tests/fixtures/speech_test.expected.json`: `{"tolerance_ms": 300, "segments": [[start_s, end_s], ...]}`.

## Phase 4: Streaming speech-to-text (Deepgram Nova-3)

**Docs used** (developers.deepgram.com, read 2026-12-08): live streaming getting-started, Finalize, Audio Keep Alive, Close Stream, Utterance End, Endpointing, Interim results, Multilingual Codeswitching, Nova-3 language prompting, models & languages, "Recovering from connection errors". Implemented against the raw WebSocket protocol with the async `websockets` library (Deepgram's SDK is thread-based).

**Chosen:** endpoint `wss://api.deepgram.com/v1/listen`, `model=nova-3` (Deepgram's Flux model has its own turn detection and `/v2/listen`; we run our own VAD + turn detector, so Nova-3). Parameters: `encoding=linear16 sample_rate=16000 channels=1 interim_results=true endpointing=300 utterance_end_ms=1000 smart_format=true`, plus `language` and (for `multi`) `language_hint` values. Auth is the `Authorization: Token` header; the key is never in the URL or logs. Control messages: `KeepAlive` (server closes after ~12 s of silence; we send when idle >= 3 s), `Finalize` at every speech_end, `CloseStream` on close.

**Hinglish.** `hi-Latn` (romanised Hindi) does not exist for Nova-3 (only older models). Options: `multi` (code-switching, with `language_hint=en` and `hi`), `hi`, or `en-IN`. Tried on a 20 s recording of mixed English/Hindi speech: `en-IN` was clearly worst (mangled the Hindi, dropped words); `hi` and `multi` both gave Devanagari for Hindi and Latin for English, `hi` got a proper noun right that `multi` missed. Default is `DEEPGRAM_LANGUAGE=multi` (the documented code-switching mode, robust if someone speaks only English); try `hi` if Hindi words matter most. Hindi comes back in Devanagari script, not romanised. One speaker, one sample: judge on your own voice.

**Flow:** speech_start -> gate opens and the 300 ms pre-roll is flushed to Deepgram -> speech_end -> `Finalize` -> gate closes 200 ms later (KeepAlive keeps the connection warm; nothing is billed while closed). `STT_GATING=false` streams continuously. Audio arriving while (re)connecting is buffered (bounded by `STT_BUFFER_MAX_S`, oldest dropped) and replayed at <= 1.2x real time. Reconnect uses exponential backoff; an invalid key is fatal and not retried.

**Turn detection** (`pipeline/turn_detector.py`): a turn ends when VAD silence (500 ms) has passed AND Deepgram's final transcript for that speech arrived (final flagged `from_finalize`/`speech_final`, or `UtteranceEnd`), with a `TURN_STT_TIMEOUT_MS` (1500) fallback. Speech that resumes before the turn ends merges into the same turn; empty transcripts are ignored. Log event `turn_end` carries `speech_end_to_final_ms` (the latency metric) and the turn count; `stt_stats` at disconnect has total turns and audio seconds sent.

**Safety limits:** `MAX_SESSION_S` (1800) and `STT_MAX_AUDIO_S` (900, audio actually sent to Deepgram). On a limit the server sends `{"type":"error",...}` and closes with 4409/4410; the browser does not auto-reconnect on 4408/4409/4410. `0` disables a limit.

### Test

```bash
docker compose up --build        # needs DEEPGRAM_API_KEY in .env
docker compose run --rm app pytest -q                      # 79 tests; the live one runs only if the key is set
docker compose run --rm -e LIVE_SECONDS=20 app pytest -q -s tests/test_stt_live.py   # prints the transcript
```

Browser: open <http://localhost:8001>, Start, speak. Grey lines are interim guesses, they turn black when final. Logs: `stt_connecting` / `stt_connected` (before you speak), `speech_start`, `transcript`, `speech_end`, `turn_end`.

## Phase 5: LLM (Anthropic Claude, streaming)

The finished user turn goes to Claude; the answer streams back token by token and the browser's **Agent:** line grows live. (No TTS yet: text only.)

**Docs used:** Anthropic Messages API streaming + models overview + `output_config.effort` / thinking docs (checked 2026-12-08). **SDK:** `anthropic==2.18.0` (`AsyncAnthropic`, `messages.stream`, `text_stream`).

**Model: `claude-haiku-5-5`** ("Fastest" in Anthropic's models overview, $0.10/$0.50 per MTok). Voice cares about time-to-first-word, so:
- `thinking: {"type":"disabled"}` (Haiku 5.5 thinks by default, which delays the first token) and `output_config.effort="low"`.
- No `temperature` / `top_p` / `top_k`: Haiku 5.5 rejects them with HTTP 400.
- `max_tokens=300`: spoken answers are short; this also caps cost per turn.
Change with `LLM_MODEL`, `LLM_EFFORT`, `LLM_THINKING` (`disabled|adaptive|omit`).

**Reliability** (`app/providers/llm_claude.py`): the SDK's own retries are off so ours are exact. 8 s first-token timeout (`LLM_FIRST_TOKEN_TIMEOUT_S`); up to 2 retries (`LLM_MAX_RETRIES`) with jittered backoff, **only** for rate-limit / overloaded / 5xx / connection errors and **only before the first token** (a retry after words were spoken would repeat them). On failure the user gets a spoken fallback line (`LLM_FALLBACK_TEXT`), never silence. Every turn logs `llm_turn` with ttft_ms, total_ms, tokens, stop_reason, attempts, fallback, cancelled.

**Conversation** (`app/pipeline/conversation.py`): per-session history; the oldest turns are dropped when over `LLM_HISTORY_TOKEN_BUDGET` (estimator calibrated against `count_tokens`; the system prompt is separate and always kept). `prompts/voice_system.txt` is ~800 tokens (limit 2000).

**Interruption:** if the user speaks while an answer is generating, the stream is cancelled, the partial answer is removed (never enters history) and the question is merged with what they say next. If that "speech" was only noise, the original question is answered anyway.

**Limits:** `LLM_MAX_CALLS_PER_SESSION=50` (close code 4411). Transcripts appear in logs only if `LOG_TRANSCRIPTS=true`. Keys stay in `.env`.

> **STT gating note:** `STT_GATING` now defaults to **false** (continuous streaming). Gating saves cost but needs more tuning of pre-roll / post-roll before it is safe to enable by default (words at the edges of an utterance can be clipped).

### Test
```bash
docker compose run --rm app pytest -q            # offline: fake Anthropic client, no key, no network
RUN_LIVE_TESTS=1 docker compose run --rm -e RUN_LIVE_TESTS=1 app pytest -q -s tests/test_llm_live.py   # 1 tiny real request
```
Live tests (Deepgram, Anthropic) only run with `RUN_LIVE_TESTS=1`. In the browser: open http://localhost:8001, Start, speak. You should see **You:** (interim -> final), the agent state go `thinking` -> `listening`, and **Agent:** growing word by word. Speak again mid-answer: the partial line disappears and one merged answer follows.

## Phase 6: Sentence chunker

`app/pipeline/chunker.py` (`SentenceChunker`, pure logic, no I/O) turns the LLM's small text deltas into speakable chunks so the future TTS can start on the first sentence instead of the whole answer.

- **API:** `feed(delta) -> list[str]`, `finish() -> list[str]` (flush the tail), `reset()` (drop pending text on cancel).
- **Split-independent:** a boundary is decided only from text already received; if a decision needs one more character (is `3.` the start of `3.5`?) it waits. So feeding char by char gives exactly the same chunks as feeding everything at once (property-tested, including random delta sizes and a fuzz test).
- **Boundaries:** `. ? ! …` and the danda `।`, only once whitespace follows (the danda needs none). Not split: `Dr. Mr. Mrs. Ms. Prof. St. vs. etc. Jr. Sr. Mt.`, dotted initialisms (`e.g.`, `i.e.`, `a.m.`, `p.m.`, `U.S.`), single-letter initials (`A. P. J.`), decimals, `1,000.50`, URLs, e-mails, and `1.` list markers. A newline always ends a chunk (list items, headings).
- **Early first chunk:** the first chunk of an answer may also end at `, ; : —` once it has `FIRST_CHUNK_MIN_WORDS` (6) words. Later chunks never do.
- **Safety valve:** more than `MAX_CHUNK_CHARS` (200) without punctuation -> cut at the last space.
- **Cleaning:** markdown (bold, italic, headings, bullets, numbered lists, backticks, code fences, links -> link text) and emoji are removed, whitespace collapsed, empty chunks never returned. Devanagari joiners (ZWJ/ZWNJ) are preserved.
- **Known limits:** a hard-wrapped sentence (newline mid-sentence) is split at the newline; `A.` as a real sentence end (`Option A. Next`) is treated as an initial; emphasis spanning two chunks loses its marks but keeps the text. Fine for voice output, where the prompt asks for plain prose.

**Session wiring:** LLM deltas -> chunker -> `Session._chunk_q` -> a task that only logs for now. Logs: `first_chunk` (`first_chunk_ms` = first LLM delta -> first chunk), `chunk_ready` (index, text, `ms_since_turn_end`), `answer_chunks_done`. On cancel (new speech / disconnect) the chunker is reset and the queue drained. The browser display is unchanged. Chunk text is logged only with `LOG_TRANSCRIPTS=true`.

```
deltas: 'Sure' ', Dr' ". Rao's" ' meeting is at 3' '.' '30 p.m' '. tod' 'ay, and' ...
chunk:  "Sure, Dr. Rao's meeting is at 3.30 p.m. today,"   <- early comma flush
chunk:  "and it should run about an hour."
chunk:  "Want me to set a reminder?"                       <- flushed by finish()
```
Test: `docker compose run --rm app pytest -q tests/test_chunker.py tests/test_session_llm.py`.

## Phase 7: Text-to-speech (Smallest AI Lightning) and the full loop

The whole loop now runs: **mic -> VAD -> Deepgram -> Claude -> sentence chunker -> Smallest TTS -> speaker**.
**Use headphones**: you can interrupt the agent (Phase 9), and without headphones it may hear itself and cut itself off.

**Docs used** (read 2026-12-08): docs.smallest.ai streaming + API reference + model card for `lightning_v3.1_pro`
(`lightning_v3.1` was retired 2026-11-30). The docs disagree with each other in places (latency 100 vs 200 ms, language
counts, whether `cancel_request` stops synthesis), so everything below marked *measured* comes from the live API.

| | |
|---|---|
| Endpoint | `wss://api.smallest.ai/waves/v1/tts/live` (`?timeout=180` = idle timeout, max 180 s) |
| Auth | `Authorization: Bearer <key>` on the handshake (server side only, never in logs) |
| Request | one JSON text frame per text chunk: `{"text","voice_id","model","sample_rate","complete_backoff_ms","session_id","request_id", "language"?, "speed"?}` |
| Response | JSON frames: `{"status":"chunk","data":{"audio":<base64 raw PCM16 LE mono>}}`, `{"status":"complete"}`, `{"status":"error","message":...}` |
| Sample rates | 8000, 16000, 24000, 44100 Hz (*measured*: 22050 is rejected). We use **24000** (44100 doubles the bandwidth) |
| Encoding | raw PCM16, no WAV header (*measured*) |
| End of input | no flag for plain requests: each request gets its own `complete` `complete_backoff_ms` after its last chunk. Default **4000 ms** (!), so we send 250 |
| Cancel | `cancel_request` stops generation but frames can still trail it; `context_close` does not stop audio (*measured*). We **close the socket and reconnect**: the only way to guarantee no stale audio |

**Voice:** `kaustubh` exists on `lightning_v3.1_pro` (Indian accent, male, Hindi + English + 9 Indian languages), so it is the default `TTS_VOICE_ID`. Other Indian options: `meher`, `rhea`, `ahan`, `aviraj` (the docs' recommended Hindi/Hinglish voices), list them all with `GET https://api.smallest.ai/waves/v1/lightning-v3.1-pro/get_voices`.

**Design (all measured on the live API):** several plain requests on one socket are synthesized strictly in order, so we send one request per sentence chunk. Context mode (`context_id`) was ~100 ms slower to first audio, so it is not used. The socket is opened at session start (pre-connect), kept alive with the API's `{"type":"ping"}`, and reconnects with backoff. Text queued before it is ready is sent on connect.

**Measured numbers** (kaustubh, 24 kHz, from this machine): pre-connect 140-210 ms (while you are still silent) - first audio **140-190 ms** after the text is sent - generation 3.7x faster than realtime - cancel -> first audio of the next answer **~310 ms** including the new connection. Full loop, one real turn: `turn_end -> first LLM delta` 1164 ms (Claude, the biggest cost), `first chunk -> first TTS audio` 147 ms, **`turn_end -> first audio sent to the browser` 1389 ms**.

**Behaviour**
- `app/providers/tts_base.py`: provider-neutral interface (`start, speak, end_of_answer, cancel, events, close`). `tts_smallest.py` implements it; Cartesia / Sarvam Bulbul only need another class.
- `app/pipeline/tts_stage.py`: forwards audio to the browser as binary frames, sends `audio_format` (sample rate) at connect so the player is configured, `state` thinking -> speaking -> listening (listening when playback is *estimated* to end: audio is queued in the browser), cancel = `clear_audio` + provider cancel.
- **Ignored while speaking:** while the agent's audio is being produced or played, your speech does not start a new answer (logged `ignored_while_speaking`). If you speak while the answer is still being synthesized (no audio yet) it is cancelled as in Phase 5.
- **Echo is off** (`ECHO_ENABLED=false`); the "Hear echo" box is hidden unless you open the page with `?debug=1`. `ECHO_ENABLED=true` is a debug mode that disables TTS (same player).
- **Failure:** if TTS fails, the answer text is already on screen, the browser gets an error message (`tts_failed` / `tts_unavailable`), and the session keeps going (a bad key or unreachable service means text-only for the session).
- **Cost guard:** `TTS_MAX_CHARS_PER_SESSION` (default 20000). When used up the browser is told once (`tts_char_limit`) and replies continue as text.
- Per-turn log `turn_metrics`: `turn_end_to_first_llm_delta_ms`, `first_chunk_to_first_audio_ms`, `turn_end_to_first_audio_sent_ms` (the key number), `audio_s`, `tts_chars`. Provider logs `tts_ttfb` per request with Smallest's session/request ids (for support), never the text or the key.
- Prompt: `prompts/voice_system.txt` now also asks for TTS-friendly text (pauses with `...` and dashes, at most one `!`, no ALL CAPS).

### Config (.env)
`SMALLEST_API_KEY`, `TTS_VOICE_ID=kaustubh`, `TTS_MODEL=lightning_v3.1_pro`, `TTS_SAMPLE_RATE=24000`, `TTS_MAX_CHARS_PER_SESSION=20000`, `ECHO_ENABLED=false`.

### Test
```bash
docker compose run --rm app pytest -q                      # offline: fake Smallest server, fake providers
docker compose run --rm -e RUN_LIVE_TESTS=1 app pytest -q -s tests/test_tts_live.py   # ~250 chars of real TTS
```
The live test saves `tests/output/hinglish_kaustubh_24000.wav`: **listen to it** to judge the voice and sample rate (try `TTS_SAMPLE_RATE=16000` or `44100` to compare).

**In the browser (headphones on):** `docker compose up`, open http://localhost:8001, Start, say something. You should see `You:` fill in, the state go **thinking -> speaking -> listening**, the `Agent:` text grow, and **hear the reply starting about 1-1.5 s after you stop talking**. Talk while it speaks: it stops (barge-in, Phase 9). Talk right after you stop and before it starts: the pending answer is dropped.


## Frontend container (port 3000)

The browser client now has its own container (`web`, nginx, `frontend/`). Open <http://localhost:3000>.
nginx serves `client/` and forwards `/ws` and `/health` to the backend container, so the browser talks to one origin and the client needs no CORS or hard-coded backend URL. The backend (<http://localhost:8001>) serves no web page, only `/health` and `/ws`. Change the port with `WEB_PORT`. The UI is a call screen: a voice orb that shows who is talking, one big button, and live captions as a chat.

## Phase 8: conversation state machine

`app/pipeline/conversation_state.py` is the single source of truth for what the agent is doing. The old ad-hoc flags (`ignored_while_speaking`, "is the TTS still playing?") are now state checks. Pure logic, one table, every transition logged.

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> LISTENING: start
    LISTENING --> LISTENING: speech_start
    LISTENING --> THINKING: turn_end
    THINKING --> LISTENING: speech_start (cancel + merge)
    THINKING --> THINKING: turn_end (restart merged answer)
    THINKING --> SPEAKING: first_audio_ready
    THINKING --> LISTENING: tts_finished (no audio / text only)
    SPEAKING --> SPEAKING: speech_start, turn_end (ignored, barge-in off)
    SPEAKING --> SPEAKING: tts_finished (all sent, still playing)
    SPEAKING --> LISTENING: playback_ended
    SPEAKING --> INTERRUPTED: user_barge_in (only if BARGE_IN_ENABLED, Phase 9)
    INTERRUPTED --> LISTENING: playback_ended
    INTERRUPTED --> THINKING: turn_end
    LISTENING --> CLOSED: disconnect
    THINKING --> CLOSED: disconnect
    SPEAKING --> CLOSED: disconnect
```

| State | Event | New state | Meaning |
|---|---|---|---|
| IDLE | start | LISTENING | pipeline is up |
| LISTENING | speech_start | LISTENING | the user began talking |
| LISTENING | turn_end | THINKING | the user finished; the answer starts |
| THINKING | speech_start | LISTENING | user talks again: answer cancelled, question merged into the next turn |
| THINKING | turn_end | THINKING | resumed / merged question restarts the answer |
| THINKING | first_audio_ready | SPEAKING | first audio frame sent to the browser |
| THINKING | tts_finished | LISTENING | answer ended with no audio (text only, TTS failed) |
| SPEAKING | speech_start, turn_end | SPEAKING | speech that has not (yet) interrupted the agent: ignored. Always ignored when `BARGE_IN_ENABLED=false` |
| SPEAKING | tts_finished | SPEAKING | the server has sent everything; the browser is still playing it |
| SPEAKING | playback_ended | LISTENING | the browser finished playing (or the safety timeout fired) |
| SPEAKING | user_barge_in | INTERRUPTED | sustained user speech (Phase 9); an illegal event when `BARGE_IN_ENABLED=false` |
| INTERRUPTED | playback_ended / turn_end | LISTENING / THINKING | |
| LISTENING, THINKING | error | LISTENING | a stage crashed: safe state |
| SPEAKING, INTERRUPTED | error | LISTENING | same, and the audio is cleared |
| any (except CLOSED) | disconnect | CLOSED | |

Anything not in the table is an **illegal transition**: logged as `illegal_transition` (state, trigger, reason, context) and ignored, never raised. The Session only fires the events above; `start` is the one event added to your list, to leave IDLE.

**Playback truth.** The server knows when it has finished *sending* audio; the browser is still playing it. The browser sends `{"type":"playback_started"}` and `{"type":"playback_ended"}` when its player queue becomes non-empty / drains. SPEAKING ends only when all audio was sent **and** the browser reported it drained (after a short `PLAYBACK_SETTLE_MS` wait, so a late frame can restart playback). A drain between two sentences does not end SPEAKING because the server has not finished sending yet. If a message is lost, a safety timer ends SPEAKING at the estimated end of the audio sent + `SPEAKING_MARGIN_MS`.

**Supervision.** Every pipeline loop (audio, STT, turns, chunks, TTS events, each LLM answer) runs under a supervisor: a crash is logged (`stage_crashed`), the machine goes to LISTENING, the browser gets `error` with code `stage_failed`, and the loop is restarted up to `STAGE_MAX_RESTARTS` times (STT is not restarted: it is marked dead and the session carries on). Shutdown cancels producers before consumers (audio, STT, turns, LLM, chunks, TTS), each step isolated, and always logs `session_closed` with `state_totals_ms`.

**Timeouts** (config): `THINKING_TIMEOUT_S` (15) without first audio: the LLM is cancelled and the spoken fallback line is said. SPEAKING is capped by the audio duration + `SPEAKING_MARGIN_MS`. LISTENING can last forever but logs `listening_long_silence` once after `LISTENING_IDLE_LOG_S`.

**Log lines.** `state_transition` carries `from`, `to`, `trigger` (the event; the JSON key `event` is already the log line's own name), `reason`, `changed`, `ms_in_prev_state`. One full turn:

```
state_transition  idle      -> listening  trigger=start             reason=session_started
state_transition  listening -> listening  trigger=speech_start      reason=user_speaking
state_transition  listening -> thinking   trigger=turn_end          reason=answer_started
state_transition  thinking  -> speaking   trigger=first_audio_ready reason=first_audio_sent   ms_in_prev_state=2.0
state_transition  speaking  -> speaking   trigger=tts_finished      reason=completed
state_transition  speaking  -> listening  trigger=playback_ended    reason=browser_playback_ended  ms_in_prev_state=382.2
state_transition  listening -> closed     trigger=disconnect        reason=session_closing
session_closed    state_totals_ms={idle: 11.9, listening: 100.1, thinking: 2.0, speaking: 382.2} illegal_transitions=0
```

Tests: `tests/test_conversation_state.py` (every legal transition, every illegal pair, barge-in gating, logging, timing) and `tests/test_session_states.py` (playback truth, lost `playback_ended`, races, disconnect in each state, a crash in each stage, THINKING timeout).


## Phase 9: barge-in

You can talk over the agent. `BARGE_IN_ENABLED` (default `true`; `false` brings back "ignore speech while speaking").

**Two ways to detect it, one outcome**
1. *Server VAD:* Silero's `barge_in` event (speech sustained for `VAD_BARGE_IN_MIN_SPEECH_MS`, default 300 ms) while the state is SPEAKING.
2. *Browser hint (fast path):* the browser measures its own mic level; if it is above -38 dBFS for 240 ms while agent audio is audible, it sends `{"type":"barge_in_hint"}` and **stops playback locally at once**. No network round trip before the agent goes quiet. The server only accepts the hint while SPEAKING (`BARGE_IN_BROWSER_HINT=false` turns the fast path off; the server tells the browser what is allowed in a `features` message).

**What happens on an interruption** (`SPEAKING -> INTERRUPTED`, trigger `user_barge_in`, reason `vad` or `browser_hint`)
- The TTS is cancelled and the browser gets `clear_audio` (it drops everything queued); the LLM stream is cancelled if it is still running; queued chunks are dropped.
- **What the user heard** is estimated from playback time (audio plays in real time from the first frame; the answer's characters are mapped onto the audio length) and cut at a word boundary. The history keeps only that part, ending with `[interrupted by the user]`; the system prompt tells the model what the marker means (do not repeat what was heard, never say the marker). If nothing had been heard yet, the answer is dropped and the question is merged into the next turn, like cancel-and-merge.
- The browser gets `{"type":"interrupted","heard":"..."}`: the answer bubble shows the heard part and the rest struck through and faded.
- The user's speech is a real turn: STT already has it (the audio never stopped), and a turn that began while the agent was speaking is dropped as echo **unless** it interrupted the agent (`interrupted_since` in the state machine).
- INTERRUPTED ends on the browser's `playback_ended` (its queue was cleared), after `INTERRUPT_CLEAR_TIMEOUT_MS`, or straight to THINKING if the user already finished (`turn_end`).

**Known limits.** "Heard" is an estimate (it assumes gapless playback). Without headphones the agent's own voice can leak into the mic and interrupt it; echo cancellation is on in the browser, raise `VAD_BARGE_IN_MIN_SPEECH_MS` or set `BARGE_IN_ENABLED=false` if it happens. The browser fast path uses a plain level threshold (`HINT_DB`, `HINT_MS` in `client/app.js`).

Tests: `tests/test_session_barge_in.py` (VAD and browser-hint paths, heard text in the history, interrupting a streaming answer, interrupting before anything was heard, clear timeout, disabled/not speaking, features message, interrupting twice).

## Personal Knowledge Engine (portfolio assistant)

The agent can answer questions about its owner (projects, experience, skills, learning) from **stored public records**,
by voice and by text. Code: `app/knowledge/`. Add your information: [knowledge/README.md](knowledge/README.md).

**How it answers.** `KnowledgeService.retrieve(question)` is transport-independent (no FastAPI/WebSocket inside), so the voice
agent, the HTTP API and a future MCP server share it. A rule-based router (no LLM call, no added latency) picks:
*structured* (SQL: counts, years of experience, "which projects use X", timelines), *semantic* (document search) or *hybrid*.
Document search fuses PostgreSQL full-text and pgvector similarity (reciprocal rank fusion); verified sources rank above unverified.
Every passage keeps its source (title, section, path, verification). Retrieval runs before the LLM request, is capped at
`KNOWLEDGE_RETRIEVAL_TIMEOUT_S` (1.5 s) and never fails a call: on a timeout or a database outage the agent says it cannot look it up.

**Public boundary.** Everything defaults to `private`. Anonymous callers (visitors, the voice agent) only ever read rows that are
`visibility='public'` and not `outdated`. Private reads and ingestion need `KNOWLEDGE_ADMIN_TOKEN`; with no token set they are disabled.
The question text and retrieved content are not logged.

**Run it.**

```bash
cp .env.example .env                      # set KNOWLEDGE_ADMIN_TOKEN to a long random value
docker compose up -d --build              # starts db (pgvector), app, web; the schema migrates itself on first use
docker compose exec app python -m app.knowledge.cli seed
```

**API** (`http://localhost:8001`, also proxied by the web container at `/api/`):

```bash
curl localhost:8001/api/knowledge/profile
curl 'localhost:8001/api/knowledge/projects?tech=MCP'
curl localhost:8001/api/knowledge/projects/voice-agent
curl localhost:8001/api/knowledge/experience          # timeline + total_years (overlaps counted once)
curl localhost:8001/api/knowledge/skills
curl -X POST localhost:8001/api/knowledge/search -H 'content-type: application/json' \
     -d '{"query":"how does barge-in work","top_k":3}'
curl -X POST localhost:8001/api/knowledge/ask -H 'content-type: application/json' \
     -d '{"question":"Explain the Voice Agent project","mode":"text"}'      # answer + sources
curl -X POST localhost:8001/api/knowledge/ingest -H "Authorization: Bearer $KNOWLEDGE_ADMIN_TOKEN" \
     -H 'content-type: application/json' \
     -d '{"filename":"notes.md","source_uri":"notes/rag.md","content":"I built a RAG pipeline...","visibility":"public","verification":"verified"}'
```

**Embeddings.** `EMBEDDING_PROVIDER=hash` (default) is an offline, free baseline that matches shared words, not meaning; full-text search
carries exact terms. For real semantic similarity set `EMBEDDING_PROVIDER=openai` with any OpenAI-compatible `/embeddings` service
(`EMBEDDING_API_URL`, `EMBEDDING_API_KEY`, `EMBEDDING_MODEL`; asked for 384 dimensions to match the column). That path is covered by a
mocked-transport test only and has not been run against a live embedding service. Changing provider means re-ingesting (delete the
rows or change the content) because stored vectors are not comparable across providers.

**Tests.** `docker compose up -d db && docker compose run --rm app pytest -q tests/test_knowledge.py` runs against a throwaway
schema in the real PostgreSQL (skipped when the database is unreachable); no paid API is used.

**Schema.** `app/knowledge/migrations/001_knowledge.sql`: `profile`, `experience`, `projects`, `skills`, `education`,
`certifications`, `knowledge_documents`, `knowledge_chunks (tsvector + vector(384))`, each with `source`, `visibility`,
`verification_status`, `created_at`, `updated_at`.

**GitHub ingestion, real embeddings (bge-small, local), resume import/approval, the read-only MCP server and the agent runtime** are documented in [knowledge/README.md](knowledge/README.md).
