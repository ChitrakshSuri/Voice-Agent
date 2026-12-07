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
