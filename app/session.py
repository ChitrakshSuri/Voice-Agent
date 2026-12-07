"""One Session per WebSocket connection."""
import asyncio
import time
import uuid

from fastapi import WebSocket, WebSocketDisconnect
from starlette.websockets import WebSocketState

from app.config import Settings
from app.protocol import Ping, Pong, parse_control
from app.utils.logging import get_logger, session_id_var

log = get_logger("session")

IDLE_CLOSE_CODE = 4408  # custom application close code: idle timeout


class Session:
    def __init__(self, ws: WebSocket, settings: Settings) -> None:
        self.ws = ws
        self.settings = settings
        self.session_id = uuid.uuid4().hex[:12]
        self._started_at = 0.0
        self._closed = False
        # Later phases: self.queues, self.tasks (VAD, STT, LLM, TTS) are created in start().

    async def start(self) -> None:
        session_id_var.set(self.session_id)
        self._started_at = time.monotonic()
        log.info("session_started")
        # Later phases: pre-connect providers and spawn pipeline tasks here.

    async def close(self) -> None:
        """Idempotent cleanup. Later phases: cancel tasks, close provider connections."""
        if self._closed:
            return
        self._closed = True
        if self.ws.client_state == WebSocketState.CONNECTED:
            try:
                await self.ws.close()
            except Exception:  # peer already gone; nothing to do
                pass
        log.info("session_closed", extra={"duration_s": round(time.monotonic() - self._started_at, 3)})

    async def run(self) -> None:
        """Receive loop. Returns when the client disconnects or goes idle."""
        idle = self.settings.ws_idle_timeout_s
        try:
            while True:
                try:
                    message = await asyncio.wait_for(self.ws.receive(), timeout=idle)
                except asyncio.TimeoutError:
                    log.warning("idle_timeout", extra={"timeout_s": idle})
                    await self.ws.close(code=IDLE_CLOSE_CODE, reason="idle timeout")
                    return

                if message["type"] == "websocket.disconnect":
                    log.info("client_disconnected", extra={"code": message.get("code")})
                    return
                if message.get("bytes") is not None:
                    await self._on_audio(message["bytes"])
                elif message.get("text") is not None:
                    await self._on_text(message["text"])
        except WebSocketDisconnect:
            log.info("client_disconnected")

    async def _on_audio(self, data: bytes) -> None:
        # Phase 1: echo. Later phases push this into the VAD/STT queue instead.
        await self.ws.send_bytes(data)

    async def _on_text(self, text: str) -> None:
        try:
            msg = parse_control(text)
        except ValueError:  # pydantic ValidationError is a ValueError
            log.warning("invalid_control_message")
            return
        if isinstance(msg, Ping):
            await self.ws.send_text(Pong().model_dump_json())
        else:
            log.debug("ignored_control_message", extra={"msg_type": msg.type})
