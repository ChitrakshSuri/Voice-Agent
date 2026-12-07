"""One Session per WebSocket connection."""
import asyncio
import contextlib
import time
import uuid

from fastapi import WebSocket, WebSocketDisconnect
from starlette.websockets import WebSocketState

from app.config import Settings
from app.pipeline.preroll import PreRollBuffer
from app.pipeline.vad_model import SileroModel, SileroVadStream
from app.pipeline.vad_state import VadConfig, VadEvent, VadStateMachine
from app.protocol import Ping, Pong, Vad, parse_control
from app.utils.logging import get_logger, session_id_var

log = get_logger("session")

IDLE_CLOSE_CODE = 4408  # custom application close code: idle timeout
AUDIO_QUEUE_MAX = 250  # 5 s of 20 ms frames; bounded so a stalled VAD can't eat memory


def vad_config_from_settings(s: Settings) -> VadConfig:
    return VadConfig(
        activation_threshold=s.vad_activation_threshold,
        deactivation_threshold=s.vad_deactivation_threshold,
        min_speech_ms=s.vad_min_speech_ms,
        min_silence_ms=s.vad_min_silence_ms,
        barge_in_min_speech_ms=s.vad_barge_in_min_speech_ms,
    )


class Session:
    def __init__(
        self,
        ws: WebSocket,
        settings: Settings,
        vad_model: SileroModel | None = None,
        vad_config: VadConfig | None = None,  # per-session override (per-tenant config later)
    ) -> None:
        self.ws = ws
        self.settings = settings
        self.session_id = uuid.uuid4().hex[:12]
        self._started_at = 0.0
        self._closed = False
        self._send_lock = asyncio.Lock()  # receive loop and VAD task both send on the socket

        self._vad_model = vad_model
        self._vad_config = vad_config or vad_config_from_settings(settings)
        self._audio_q: asyncio.Queue[bytes] = asyncio.Queue(maxsize=AUDIO_QUEUE_MAX)
        self._vad_task: asyncio.Task | None = None
        self._vad_stream: SileroVadStream | None = None
        self._vad_sm = VadStateMachine(self._vad_config)
        self._preroll = PreRollBuffer(settings.vad_preroll_ms)
        self._overflowed = False

    async def start(self) -> None:
        session_id_var.set(self.session_id)  # set BEFORE create_task: the task copies the context
        self._started_at = time.monotonic()
        log.info("session_started", extra={"vad": self._vad_model is not None})
        if self._vad_model is not None:
            self._vad_stream = SileroVadStream(self._vad_model, self.settings.vad_slow_inference_ms)
            self._vad_task = asyncio.create_task(self._vad_loop(), name=f"vad-{self.session_id}")

    async def close(self) -> None:
        """Idempotent cleanup: cancel tasks, then close the socket."""
        if self._closed:
            return
        self._closed = True
        if self._vad_task is not None:
            self._vad_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._vad_task
        if self._vad_stream is not None and self._vad_stream.chunks:
            v = self._vad_stream
            log.info("vad_stats", extra={
                "chunks": v.chunks,
                "infer_mean_ms": round(v.infer_total_ms / v.chunks, 3),
                "infer_max_ms": round(v.infer_max_ms, 3),
            })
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

    # ---- sending (one lock so two tasks never interleave on the socket) ----
    async def _send_bytes(self, data: bytes) -> None:
        async with self._send_lock:
            await self.ws.send_bytes(data)

    async def _send_text(self, text: str) -> None:
        async with self._send_lock:
            await self.ws.send_text(text)

    # ---- incoming ----
    async def _on_audio(self, data: bytes) -> None:
        await self._send_bytes(data)  # echo, unchanged from Phase 1
        if self._vad_task is None:
            return
        if self._audio_q.full():  # VAD fell >5 s behind: drop the oldest frame, keep going
            self._audio_q.get_nowait()
            if not self._overflowed:
                self._overflowed = True
                log.warning("vad_queue_overflow")
        else:
            self._overflowed = False
        self._audio_q.put_nowait(data)

    async def _on_text(self, text: str) -> None:
        try:
            msg = parse_control(text)
        except ValueError:  # pydantic ValidationError is a ValueError
            log.warning("invalid_control_message")
            return
        if isinstance(msg, Ping):
            await self._send_text(Pong().model_dump_json())
        else:
            log.debug("ignored_control_message", extra={"msg_type": msg.type})

    # ---- VAD stage: audio queue -> re-framer -> model -> state machine -> events ----
    async def _vad_loop(self) -> None:
        stream = self._vad_stream
        in_thread = self.settings.vad_inference_in_thread
        try:
            while True:
                frame = await self._audio_q.get()
                self._preroll.push(frame)  # always, before the VAD sees this frame
                # Inline by default: ~0.3 ms per 32 ms chunk (measured), less than a thread hop.
                chunks = await asyncio.to_thread(stream.push, frame) if in_thread else stream.push(frame)
                for chunk in chunks:
                    for event in self._vad_sm.update(chunk.prob, chunk.t_ms):
                        await self._on_vad_event(event)
        except WebSocketDisconnect:
            log.info("vad_loop_stopped_socket_closed")
        except Exception:
            if self.ws.client_state == WebSocketState.CONNECTED:
                log.exception("vad_loop_crashed")  # a real bug: make it loud
            else:  # Starlette raises RuntimeError when sending on a socket that just closed
                log.info("vad_loop_stopped_socket_closed")

    async def _on_vad_event(self, ev: VadEvent) -> None:
        fields = {"onset_ms": round(ev.t_ms), "detected_ms": round(ev.detected_ms)}
        if ev.kind == "speech_start":
            audio = self._preroll.on_speech_start()
            log.info("speech_start", extra={**fields, "buffered_ms": len(audio) // 32})
            await self._send_text(Vad(speaking=True).model_dump_json())
        elif ev.kind == "barge_in":
            log.info("barge_in_speech", extra=fields)  # consumed by the interruption logic later
        elif ev.kind == "speech_end":
            audio = self._preroll.on_speech_end()
            log.info("speech_end", extra={
                "ended_ms": round(ev.t_ms), "detected_ms": round(ev.detected_ms),
                "utterance_ms": round(ev.duration_ms), "audio_ms": len(audio) // 32,
                "truncated": self._preroll.truncated,
            })
            await self._send_text(Vad(speaking=False).model_dump_json())
