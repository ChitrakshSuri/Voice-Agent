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
