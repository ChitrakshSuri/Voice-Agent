# Voice Agent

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
docker compose up --build         # serves on http://localhost:8001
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

Served by FastAPI at `/` (plain HTML + JS, no framework). Open <http://localhost:8001>.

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
