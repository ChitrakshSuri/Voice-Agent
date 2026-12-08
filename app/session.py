"""One Session per WebSocket connection.

Per-session pipeline (each stage is a cancellable task, connected by queues):

  browser audio -> _audio_q -> [audio loop: pre-roll, VAD, state machine, STT gate] -> STT provider
  STT provider events -> [stt loop] -> browser transcripts + TurnDetector -> _turn_q -> [turn loop]
  turn_end -> [llm task: Claude streaming] -> browser (assistant transcript, state)
                                   \\-> chunker -> _chunk_q -> [chunk loop: logs; TTS goes here later]
"""
import asyncio
import contextlib
import time
import uuid
from dataclasses import dataclass
from typing import Callable

from fastapi import WebSocket, WebSocketDisconnect
from starlette.websockets import WebSocketState

from app.config import Settings
from app.pipeline.audio_gate import AudioGate
from app.pipeline.chunker import SentenceChunker
from app.pipeline.conversation import Conversation
from app.pipeline.preroll import PreRollBuffer
from app.pipeline.tts_stage import TTSStage
from app.pipeline.turn_detector import EmptyTurn, LateTranscript, TurnDetector, TurnEnd, TurnEvent
from app.pipeline.vad_model import SileroModel, SileroVadStream
from app.pipeline.vad_state import VadConfig, VadEvent, VadStateMachine
from app.prompts import load_system_prompt
from app.protocol import AudioFormat, Error, Ping, Pong, State, Transcript, Vad, parse_control
from app.providers.llm_base import LLMProvider, LLMStats
from app.providers.stt_base import STTEvent, STTProvider
from app.providers.tts_base import TTSProvider
from app.utils.logging import get_logger, session_id_var

log = get_logger("session")

# Custom WebSocket close codes. The browser treats these as final and does NOT auto-reconnect.
IDLE_CLOSE_CODE = 4408
MAX_SESSION_CLOSE_CODE = 4409
AUDIO_LIMIT_CLOSE_CODE = 4410
LLM_LIMIT_CLOSE_CODE = 4411

AUDIO_QUEUE_MAX = 250  # 5 s of 20 ms frames; bounded so a stalled VAD can't eat memory
BYTES_PER_MS = 32  # 16 kHz * 2 bytes


@dataclass(frozen=True)
class Chunk:
    """A speakable piece of the answer, queued for the (future) TTS stage."""
    index: int
    text: str
    ms_since_turn_end: float
    answer_id: int = 0


@dataclass(frozen=True)
class EndOfAnswer:
    chunks: int
    answer_id: int = 0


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
        llm: LLMProvider | None = None,
        tts_factory: Callable[[], TTSProvider] | None = None,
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

        # LLM stage (needs STT: its input is the finished turn)
        self._llm = llm
        self._conv = Conversation(settings.llm_history_token_budget)
        self._system_prompt = ""
        self._llm_task: asyncio.Task | None = None
        self._llm_calls = 0
        self._inflight_text: str | None = None  # user text whose answer is being generated
        self._merge_prefix: str | None = None  # cancelled turn's text, to merge into the next turn
        self._turn_end_ms = 0.0  # when the turn being answered ended (for chunk latency metrics)

        # Chunker stage: LLM deltas -> sentence chunks -> queue (TTS will consume it later)
        self._chunker = SentenceChunker(settings.first_chunk_min_words, settings.max_chunk_chars)
        self._chunk_q: asyncio.Queue[Chunk | EndOfAnswer] = asyncio.Queue()
        self._chunk_task: asyncio.Task | None = None

        # Speech output stage (TTS): needs the LLM; with ECHO_ENABLED (debug) the player is busy with the echo
        self._tts_factory = tts_factory
        self._stage: TTSStage | None = None
        self._answer_id = 0
        self._ignore_turn = False  # the user started speaking while the agent was speaking: drop that turn

    async def start(self) -> None:
        session_id_var.set(self.session_id)  # set BEFORE create_task: tasks copy the context
        self._started_at = time.monotonic()
        stt_on = self._stt_factory is not None and self._vad_model is not None
        if not stt_on:
            self._llm = None  # the LLM's input is the turn detector's output
        log.info("session_started", extra={
            "vad": self._vad_model is not None, "stt": stt_on, "llm": self._llm is not None})
        if self._llm is not None:
            self._system_prompt = await asyncio.to_thread(load_system_prompt, self.settings.llm_system_prompt_path)
        if self._vad_model is not None:
            self._vad_stream = SileroVadStream(self._vad_model, self.settings.vad_slow_inference_ms)
            if stt_on:
                self._stt = self._stt_factory()
                await self._stt.start()  # pre-connect: the socket opens while the user is still silent
                self._stt_task = asyncio.create_task(self._stt_loop(), name=f"stt-{self.session_id}")
                self._turn_task = asyncio.create_task(self._turn_loop(), name=f"turn-{self.session_id}")
                if self._llm is not None:
                    if self._tts_factory is not None and self.settings.echo_enabled:
                        log.warning("tts_disabled", extra={"reason": "ECHO_ENABLED=true is a debug mode without TTS"})
                    elif self._tts_factory is not None:
                        await self._start_tts()
                    self._chunk_task = asyncio.create_task(self._chunk_loop(), name=f"chunks-{self.session_id}")
            self._audio_task = asyncio.create_task(self._audio_loop(), name=f"audio-{self.session_id}")
            await self._send_state("listening")

    async def close(self) -> None:
        """Idempotent cleanup: stop tasks, close the provider, then the socket."""
        if self._closed:
            return
        self._closed = True
        if self._turn_timer is not None:
            self._turn_timer.cancel()
        await self._cancel(self._audio_task)
        await self._cancel(self._llm_task)
        await self._cancel(self._chunk_task)
        self._discard_chunks()
        if self._stage is not None:
            self._stage.cancel("disconnect")
            await self._stage.close()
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
                "llm_calls": self._llm_calls,
                "tts_chars": self._stage.chars_total if self._stage else 0,
                "tts_audio_s": round(self._stage.audio_s_total, 1) if self._stage else 0.0,
                "history_messages": len(self._conv.messages),
                "history_dropped": self._conv.dropped,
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
        if self.settings.echo_enabled:  # debug only: the same player now plays the agent's voice
            await self._send_bytes(data)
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
            if self._llm is not None:
                if self._stage is not None and self._stage.is_speaking():
                    # No barge-in yet (Phase 9): the agent would hear itself. Ignore this speech.
                    log.info("ignored_while_speaking", extra={"what": "speech_start"})
                    self._ignore_turn = True
                else:
                    self._cancel_llm_for_new_speech()  # the user is talking again: drop the pending answer
                    if self._stage is not None:
                        self._stage.cancel("new_speech")  # text already sent to TTS, no audio yet
                    await self._send_state("listening")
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
            elif isinstance(ev, EmptyTurn):
                if self._ignore_turn:  # speech that began while the agent was speaking: nothing to resume
                    self._ignore_turn = False
                else:
                    # The interruption turned out to be noise: answer the cancelled question after all.
                    self._begin_llm_turn("")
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
            if self._ignore_turn or (self._stage is not None and self._stage.is_speaking()):
                # the agent's own voice (or the user talking over it): do not start a new answer from it
                log.info("ignored_while_speaking", extra={"what": "turn", "chars": len(turn.text)})
                self._ignore_turn = False
                continue
            self._begin_llm_turn(turn.text)

    # ---- LLM stage ----
    async def _send_state(self, state: str) -> None:
        if self._llm is not None:
            with contextlib.suppress(Exception):  # socket may have just closed
                await self._send_text(State(state=state).model_dump_json())

    async def _send_assistant(self, text: str, final: bool) -> None:
        await self._send_text(Transcript(role="assistant", text=text, final=final).model_dump_json())

    def _cancel_llm_for_new_speech(self) -> None:
        """User spoke again while an answer is still being generated: cancel the stream, drop the
        partial answer and remember the question so it merges into the user's next turn."""
        task = self._llm_task
        if task is None or task.done() or self._inflight_text is None:
            return  # nothing generating (or the answer already completed): a normal new turn
        log.info("llm_cancelled_new_speech")
        if self._stage is not None:
            self._stage.cancel("new_speech")  # also stops speech already queued for the cancelled answer
        self._conv.discard_last_user()  # the question is re-added, merged, with the next turn
        self._merge_prefix = self._inflight_text
        self._inflight_text = None
        task.cancel()

    def _begin_llm_turn(self, new_text: str) -> None:
        """Start answering. `new_text` is merged with a previously cancelled question, if any;
        an empty `new_text` resumes that cancelled question on its own."""
        if self._llm is None or self._closed:
            return
        self._cancel_llm_for_new_speech()  # defensive: never run two answers at once
        self._turn_end_ms = _now_ms()
        text = new_text.strip()
        merged = False
        if self._merge_prefix:
            merged = bool(text)
            text = f"{self._merge_prefix} {text}".strip()
            self._merge_prefix = None
        if not text:
            return
        if merged:
            log.info("turn_merged", extra={"chars": len(text)})
        self._llm_task = asyncio.create_task(self._run_llm_turn(text), name=f"llm-{self.session_id}")

    async def _run_llm_turn(self, text: str) -> None:
        cap = self.settings.llm_max_calls_per_session
        if cap > 0 and self._llm_calls >= cap:
            log.warning("llm_call_limit_reached", extra={"limit": cap})
            await self._end_with(LLM_LIMIT_CLOSE_CODE, "llm_limit", "Conversation limit for this session reached.")
            return
        self._llm_calls += 1
        self._conv.add_user(text)
        self._inflight_text = text
        before = self._conv.dropped
        history = self._conv.for_request()  # trims the oldest turns if over the token budget
        if self._conv.dropped > before:
            log.info("history_trimmed", extra={"dropped": self._conv.dropped - before, "kept": len(history)})
        stats = LLMStats()
        answer = ""
        self._discard_chunks()  # nothing from a previous answer may reach the TTS stage
        self._answer_id += 1
        aid = self._answer_id
        if self._stage is not None:
            self._stage.begin_answer(aid, self._turn_end_ms)
        timing = {"first_delta_ms": None, "count": 0, "answer_id": aid}
        await self._send_state("thinking")
        try:
            async for delta in self._llm.stream(self._system_prompt, history, stats):
                if timing["first_delta_ms"] is None:
                    timing["first_delta_ms"] = _now_ms()
                    if self._stage is not None:
                        self._stage.note_first_delta(aid)
                answer += delta
                await self._send_assistant(answer, final=False)  # the line grows live in the UI
                self._emit_chunks(self._chunker.feed(delta), timing)
        except asyncio.CancelledError:
            self._discard_chunks()  # cancelled: pending text and queued chunks are dropped
            if self._stage is not None:
                self._stage.cancel("llm_cancelled")
            with contextlib.suppress(Exception):
                await self._send_assistant("", final=True)  # empty final = "remove the partial line"
            raise
        except Exception:
            log.exception("llm_turn_crashed")
            if not answer:
                answer = self.settings.llm_fallback_text
                self._emit_chunks(self._chunker.feed(answer), timing)
        self._emit_chunks(self._chunker.finish(), timing)  # flush the tail of the answer
        self._chunk_q.put_nowait(EndOfAnswer(timing["count"], aid))
        self._inflight_text = None  # answered: from now on a new speech is a normal new turn
        if answer:
            self._conv.add_assistant(answer)
            await self._send_assistant(answer, final=True)
            if self.settings.log_transcripts:
                log.info("assistant_reply", extra={"text": answer})
        if self._stage is None:  # with TTS the stage sends `speaking`, then `listening` when playback ends
            await self._send_state("listening")

    # ---- chunker stage ----
    def _emit_chunks(self, texts: list[str], timing: dict) -> None:
        for text in texts:
            now = _now_ms()
            chunk = Chunk(timing["count"], text, round(now - self._turn_end_ms, 1), timing["answer_id"])
            if chunk.index == 0 and timing["first_delta_ms"] is not None:
                log.info("first_chunk", extra={
                    "first_chunk_ms": round(now - timing["first_delta_ms"], 1),  # first LLM delta -> first chunk
                    "first_delta_ms_since_turn_end": round(timing["first_delta_ms"] - self._turn_end_ms, 1),
                    "chunk_ms_since_turn_end": chunk.ms_since_turn_end,
                })
            timing["count"] += 1
            self._chunk_q.put_nowait(chunk)

    def _discard_chunks(self) -> None:
        """Forget pending chunker text and drain the queue (new speech, cancellation, disconnect)."""
        self._chunker.reset()
        while not self._chunk_q.empty():
            self._chunk_q.get_nowait()

    async def _chunk_loop(self) -> None:
        """Logs each chunk and hands it to the TTS stage (if there is one), in order."""
        while True:
            item = await self._chunk_q.get()
            if isinstance(item, EndOfAnswer):
                log.info("answer_chunks_done", extra={"chunks": item.chunks})
                if self._stage is not None:
                    await self._stage.end_of_answer(item.answer_id)
                continue
            extra = {"index": item.index, "ms_since_turn_end": item.ms_since_turn_end, "chars": len(item.text)}
            if self.settings.log_transcripts:
                extra["text"] = item.text
            log.info("chunk_ready", extra=extra)
            if self._stage is not None:
                await self._stage.speak(item.answer_id, item.text)

    # ---- TTS stage ----
    async def _start_tts(self) -> None:
        stage = TTSStage(
            self._tts_factory(),
            send_audio=self._send_bytes,
            send_text=self._send_text,
            on_speaking=lambda: self._send_state("speaking"),
            on_listening=lambda: self._send_state("listening"),
            max_chars=self.settings.tts_max_chars_per_session,
        )
        await stage.start()  # pre-connects the TTS socket while the user is still silent
        self._stage = stage
        await self._send_text(AudioFormat(sample_rate=stage.sample_rate).model_dump_json())
