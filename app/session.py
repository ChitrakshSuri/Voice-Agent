"""One Session per WebSocket connection.

Per-session pipeline (each stage is a cancellable task, connected by queues):

  browser audio -> _audio_q -> [audio loop: pre-roll, VAD, state machine, STT gate] -> STT provider
  STT provider events -> [stt loop] -> browser transcripts + TurnDetector -> _turn_q -> [turn loop]
"""
import asyncio
import contextlib
import time
import uuid
from typing import Callable

from fastapi import WebSocket, WebSocketDisconnect
from starlette.websockets import WebSocketState

from app.config import Settings
from app.pipeline.audio_gate import AudioGate
from app.pipeline.preroll import PreRollBuffer
from app.pipeline.turn_detector import LateTranscript, TurnDetector, TurnEnd, TurnEvent
from app.pipeline.vad_model import SileroModel, SileroVadStream
from app.pipeline.vad_state import VadConfig, VadEvent, VadStateMachine
from app.protocol import Error, Ping, Pong, Transcript, Vad, parse_control
from app.providers.stt_base import STTEvent, STTProvider
from app.utils.logging import get_logger, session_id_var

log = get_logger("session")

# Custom WebSocket close codes. The browser treats these as final and does NOT auto-reconnect.
IDLE_CLOSE_CODE = 4408
MAX_SESSION_CLOSE_CODE = 4409
AUDIO_LIMIT_CLOSE_CODE = 4410

AUDIO_QUEUE_MAX = 250  # 5 s of 20 ms frames; bounded so a stalled VAD can't eat memory
BYTES_PER_MS = 32  # 16 kHz * 2 bytes


def vad_config_from_settings(s: Settings) -> VadConfig:
    return VadConfig(
        activation_threshold=s.vad_activation_threshold,
        deactivation_threshold=s.vad_deactivation_threshold,
        min_speech_ms=s.vad_min_speech_ms,
        min_silence_ms=s.vad_min_silence_ms,
        barge_in_min_speech_ms=s.vad_barge_in_min_speech_ms,
    )


def _now_ms() -> float:
    return time.monotonic() * 1000


class Session:
    def __init__(
        self,
        ws: WebSocket,
        settings: Settings,
        vad_model: SileroModel | None = None,
        vad_config: VadConfig | None = None,  # per-session override (per-tenant config later)
        stt_factory: Callable[[], STTProvider] | None = None,
    ) -> None:
        self.ws = ws
        self.settings = settings
        self.session_id = uuid.uuid4().hex[:12]
        self._started_at = 0.0
        self._closed = False
        self._stopping = False  # a limit was hit: stop feeding the pipeline
        self._send_lock = asyncio.Lock()  # several tasks send on the socket

        # VAD stage
        self._vad_model = vad_model
        self._vad_config = vad_config or vad_config_from_settings(settings)
        self._audio_q: asyncio.Queue[bytes] = asyncio.Queue(maxsize=AUDIO_QUEUE_MAX)
        self._audio_task: asyncio.Task | None = None
        self._vad_stream: SileroVadStream | None = None
        self._vad_sm = VadStateMachine(self._vad_config)
        self._preroll = PreRollBuffer(settings.vad_preroll_ms)
        self._overflowed = False
        self._audio_ms = 0.0  # audio clock: how much audio the audio loop has processed

        # STT stage (only with a VAD model: gating and turn detection both need VAD events)
        self._stt_factory = stt_factory
        self._stt: STTProvider | None = None
        self._stt_task: asyncio.Task | None = None
        self._stt_dead = False
        self._stt_audio_ms = 0.0  # audio actually sent to the provider (what we pay for)
        self._gate = AudioGate(settings.stt_gate_tail_ms, enabled=settings.stt_gating)

        # Turn detection
        self._turn = TurnDetector(settings.turn_stt_timeout_ms)
        self._turn_q: asyncio.Queue[TurnEnd] = asyncio.Queue()
        self._turn_task: asyncio.Task | None = None
        self._turn_timer: asyncio.TimerHandle | None = None

    async def start(self) -> None:
        session_id_var.set(self.session_id)  # set BEFORE create_task: tasks copy the context
        self._started_at = time.monotonic()
        stt_on = self._stt_factory is not None and self._vad_model is not None
        log.info("session_started", extra={"vad": self._vad_model is not None, "stt": stt_on})
        if self._vad_model is not None:
            self._vad_stream = SileroVadStream(self._vad_model, self.settings.vad_slow_inference_ms)
            if stt_on:
                self._stt = self._stt_factory()
                await self._stt.start()  # pre-connect: the socket opens while the user is still silent
                self._stt_task = asyncio.create_task(self._stt_loop(), name=f"stt-{self.session_id}")
                self._turn_task = asyncio.create_task(self._turn_loop(), name=f"turn-{self.session_id}")
            self._audio_task = asyncio.create_task(self._audio_loop(), name=f"audio-{self.session_id}")

    async def close(self) -> None:
        """Idempotent cleanup: stop tasks, close the provider, then the socket."""
        if self._closed:
            return
        self._closed = True
        if self._turn_timer is not None:
            self._turn_timer.cancel()
        await self._cancel(self._audio_task)
        if self._stt is not None:
            await self._stt.close()  # flushes, then its event stream ends with `closed`
        await self._cancel(self._stt_task)
        await self._cancel(self._turn_task)
        if self._vad_stream is not None and self._vad_stream.chunks:
            v = self._vad_stream
            log.info("vad_stats", extra={
                "chunks": v.chunks,
                "infer_mean_ms": round(v.infer_total_ms / v.chunks, 3),
                "infer_max_ms": round(v.infer_max_ms, 3),
            })
        if self._stt is not None:
            log.info("stt_stats", extra={
                "turns": self._turn.turn_count,
                "audio_sent_s": round(self._stt_audio_ms / 1000, 1),
            })
        if self.ws.client_state == WebSocketState.CONNECTED:
            try:
                await self.ws.close()
            except Exception:  # peer already gone; nothing to do
                pass
        log.info("session_closed", extra={"duration_s": round(time.monotonic() - self._started_at, 3)})

    @staticmethod
    async def _cancel(task: asyncio.Task | None) -> None:
        if task is None:
            return
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task

    async def run(self) -> None:
        """Receive loop. Returns when the client disconnects, goes idle or hits a limit."""
        idle = self.settings.ws_idle_timeout_s
        max_s = self.settings.max_session_s
        try:
            while True:
                remaining = max_s - (time.monotonic() - self._started_at) if max_s > 0 else float("inf")
                try:
                    message = await asyncio.wait_for(self.ws.receive(), timeout=max(0.0, min(idle, remaining)))
                except asyncio.TimeoutError:
                    if remaining <= idle:
                        log.warning("max_session_reached", extra={"max_session_s": max_s})
                        await self._end_with(MAX_SESSION_CLOSE_CODE, "max_session", "Session time limit reached.")
                    else:
                        log.warning("idle_timeout", extra={"timeout_s": idle})
                        await self.ws.close(code=IDLE_CLOSE_CODE, reason="idle timeout")
                    return

                if message["type"] == "websocket.disconnect":
                    log.info("client_disconnected", extra={"code": message.get("code")})
                    return
                if self._stopping:  # a limit closed the socket from another task
                    return
                if message.get("bytes") is not None:
                    await self._on_audio(message["bytes"])
                elif message.get("text") is not None:
                    await self._on_text(message["text"])
        except WebSocketDisconnect:
            log.info("client_disconnected")

    async def _end_with(self, code: int, error_code: str, message: str) -> None:
        """Tell the browser why, then close with a code it will not auto-reconnect on."""
        self._stopping = True
        with contextlib.suppress(Exception):
            await self._send_text(Error(code=error_code, message=message).model_dump_json())
            await self.ws.close(code=code, reason=error_code)

    # ---- sending (one lock so tasks never interleave on the socket) ----
    async def _send_bytes(self, data: bytes) -> None:
        async with self._send_lock:
            await self.ws.send_bytes(data)

    async def _send_text(self, text: str) -> None:
        async with self._send_lock:
            await self.ws.send_text(text)

    # ---- incoming ----
    async def _on_audio(self, data: bytes) -> None:
        await self._send_bytes(data)  # echo, unchanged since Phase 1
        if self._audio_task is None:
            return
        if self._audio_q.full():  # pipeline fell >5 s behind: drop the oldest frame, keep going
            self._audio_q.get_nowait()
            if not self._overflowed:
                self._overflowed = True
                log.warning("audio_queue_overflow")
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

    # ---- audio stage: queue -> pre-roll -> VAD -> state machine -> gate -> STT ----
    async def _audio_loop(self) -> None:
        stream = self._vad_stream
        in_thread = self.settings.vad_inference_in_thread
        try:
            while not self._stopping:
                frame = await self._audio_q.get()
                self._audio_ms += len(frame) / BYTES_PER_MS  # END time of this frame
                self._preroll.push(frame)  # always, before the VAD sees this frame
                was_open = self._gate.is_open(self._audio_ms)
                # Inline by default: ~0.3 ms per 32 ms chunk (measured), less than a thread hop.
                chunks = await asyncio.to_thread(stream.push, frame) if in_thread else stream.push(frame)
                for chunk in chunks:
                    for event in self._vad_sm.update(chunk.prob, chunk.t_ms):
                        await self._on_vad_event(event)
                # Frames that opened the gate are inside the pre-roll flush; send the rest here.
                if was_open and self._gate.is_open(self._audio_ms):
                    await self._stt_send(frame)
        except WebSocketDisconnect:
            log.info("audio_loop_stopped_socket_closed")
        except Exception:
            if self.ws.client_state == WebSocketState.CONNECTED:
                log.exception("audio_loop_crashed")  # a real bug: make it loud
            else:  # Starlette raises RuntimeError when sending on a socket that just closed
                log.info("audio_loop_stopped_socket_closed")

    async def _on_vad_event(self, ev: VadEvent) -> None:
        fields = {"onset_ms": round(ev.t_ms), "detected_ms": round(ev.detected_ms)}
        if ev.kind == "speech_start":
            backlog = self._preroll.on_speech_start()  # pre-roll + speech so far
            log.info("speech_start", extra={**fields, "buffered_ms": len(backlog) // BYTES_PER_MS})
            await self._send_text(Vad(speaking=True).model_dump_json())
            if self._stt is not None:
                if self._gate.on_speech_start(self._audio_ms):
                    await self._stt_send(backlog)  # gate was closed: start with the pre-roll
                self._dispatch_turn(self._turn.on_speech_start(_now_ms()))
        elif ev.kind == "barge_in":
            log.info("barge_in_speech", extra=fields)  # consumed by the interruption logic later
        elif ev.kind == "speech_end":
            audio = self._preroll.on_speech_end()
            log.info("speech_end", extra={
                "ended_ms": round(ev.t_ms), "detected_ms": round(ev.detected_ms),
                "utterance_ms": round(ev.duration_ms), "audio_ms": len(audio) // BYTES_PER_MS,
                "truncated": self._preroll.truncated,
            })
            await self._send_text(Vad(speaking=False).model_dump_json())
            if self._stt is not None:
                self._gate.on_speech_end(self._audio_ms)
                if not self._stt_dead:
                    await self._stt.finalize()  # flush the last words now
                self._dispatch_turn(self._turn.on_speech_end(_now_ms()))

    async def _stt_send(self, data: bytes) -> None:
        if self._stt is None or self._stt_dead or not data:
            return
        cap_s = self.settings.stt_max_audio_s
        if cap_s > 0 and self._stt_audio_ms + len(data) / BYTES_PER_MS > cap_s * 1000:
            log.warning("stt_audio_limit_reached", extra={"limit_s": cap_s})
            await self._end_with(AUDIO_LIMIT_CLOSE_CODE, "audio_limit", "Audio limit for this session reached.")
            return
        self._stt_audio_ms += len(data) / BYTES_PER_MS
        await self._stt.send_audio(data)

    # ---- STT stage: provider events -> browser + turn detector ----
    async def _stt_loop(self) -> None:
        try:
            async for ev in self._stt.events():
                try:
                    await self._on_stt_event(ev)
                except WebSocketDisconnect:
                    raise
                except Exception:
                    # One bad event must not end transcription for the whole session.
                    if self.ws.client_state == WebSocketState.CONNECTED:
                        log.exception("stt_event_failed", extra={"kind": ev.kind})
        except WebSocketDisconnect:
            pass

    async def _on_stt_event(self, ev: STTEvent) -> None:
        now = _now_ms()
        if ev.kind == "interim":
            await self._send_transcript(ev.text, final=False)
            self._dispatch_turn(self._turn.on_interim(ev.text, now))
        elif ev.kind == "final":
            if ev.text:
                await self._send_transcript(ev.text, final=True)
            self._dispatch_turn(self._turn.on_final(ev.text, now, ev.speech_final, ev.from_finalize))
        elif ev.kind == "utterance_end":
            self._dispatch_turn(self._turn.on_utterance_end(now))
        elif ev.kind == "error":
            log.error("stt_error", extra={"detail": ev.message, "fatal": ev.fatal})
            if ev.fatal:
                self._stt_dead = True
                await self._send_text(Error(code="stt_failed", message=ev.message).model_dump_json())
        elif ev.kind == "closed":
            log.info("stt_closed")

    async def _send_transcript(self, text: str, final: bool) -> None:
        if self.settings.log_transcripts:
            log.info("transcript", extra={"final": final, "text": text})
        await self._send_text(Transcript(text=text, final=final).model_dump_json())

    # ---- turn stage ----
    def _dispatch_turn(self, events: list[TurnEvent]) -> None:
        for ev in events:
            if isinstance(ev, TurnEnd):
                self._turn_q.put_nowait(ev)
            elif isinstance(ev, LateTranscript):
                log.warning("late_transcript_dropped", extra={"chars": len(ev.text)})
        # (re)arm the timeout fallback for whatever the detector is waiting on now
        if self._turn_timer is not None:
            self._turn_timer.cancel()
            self._turn_timer = None
        deadline = self._turn.deadline_ms
        if deadline is not None and not self._closed:
            delay = max(0.0, (deadline - _now_ms()) / 1000)
            self._turn_timer = asyncio.get_running_loop().call_later(delay, self._on_turn_timeout)

    def _on_turn_timeout(self) -> None:
        self._turn_timer = None
        self._dispatch_turn(self._turn.tick(_now_ms()))

    async def _turn_loop(self) -> None:
        """Consumes finished turns. Phase 5 replaces the body with the LLM call."""
        while True:
            turn = await self._turn_q.get()
            extra = {
                "turn": turn.turn_index, "reason": turn.reason,
                "speech_end_to_final_ms": round(turn.speech_end_to_final_ms),
            }
            if self.settings.log_transcripts:
                extra["text"] = turn.text
            log.info("turn_end", extra=extra)
