"""One Session per WebSocket connection.

Per-session pipeline (each stage is a cancellable task, connected by queues):

  browser audio -> _audio_q -> [audio loop: pre-roll, VAD, state machine, STT gate] -> STT provider
  STT provider events -> [stt loop] -> browser transcripts + TurnDetector -> _turn_q -> [turn loop]
  turn_end -> [llm task: Claude streaming] -> browser (assistant transcript, state)
                                   \\-> chunker -> _chunk_q -> [chunk loop] -> TTS stage -> browser audio

`self.machine` (pipeline/conversation_state.py) is the single source of truth for "what is the agent doing":
every decision that used to be an ad-hoc flag is a state check, and every state change is sent to the browser.
Every long-running task is started through `_supervise`: a crash is logged, the machine goes to its safe state
(LISTENING), the browser gets an `error` message, and the session keeps running when possible.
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
from app.pipeline.conversation_state import ConversationMachine, Event, Result, State as CState
from app.pipeline.preroll import PreRollBuffer
from app.pipeline.tts_stage import TTSStage
from app.pipeline.turn_detector import EmptyTurn, LateTranscript, TurnDetector, TurnEnd, TurnEvent
from app.pipeline.vad_model import SileroModel, SileroVadStream
from app.pipeline.vad_state import VadConfig, VadEvent, VadStateMachine
from app.prompts import load_system_prompt
from app.protocol import (AudioFormat, BargeInHint, Error, Features, Interrupted, PlaybackEnded, PlaybackStarted,
                          Ping, Pong, State, Transcript, Vad, parse_control)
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
INTERRUPTED_MARK = "[interrupted by the user]"  # appended to the part of an answer the user heard, in the history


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

        # Conversation state machine + everything that hangs off it
        self.machine = ConversationMachine(barge_in_enabled=settings.barge_in_enabled)
        self._timers: dict[str, asyncio.TimerHandle] = {}  # thinking / speaking / listening / settle
        self._bg: set[asyncio.Task] = set()  # fire-and-forget tasks (state messages, fallbacks), cancelled on close
        self._restarts: dict[str, int] = {}
        self._tts_done = False  # all audio of the current answer was sent to the browser
        self._pb_started = False  # the browser reported playback_started for the current answer
        self._browser_playing = False  # the browser's player queue is non-empty (from its messages)
        self._turn_started_ms = 0.0  # when the user's current/last speech burst began
        self._spoken_chunks: list[str] = []  # chunks of the current answer handed to the TTS (for "what was heard")
        self._interrupt_heard = ""  # heard text of an interruption that cancelled a still-streaming answer
        self._cancel_mode: str | None = None  # why the LLM task is being cancelled: "barge_in" (else new speech)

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
        self._turn_q: asyncio.Queue[tuple[TurnEnd, float]] = asyncio.Queue()  # (turn, when its speech began)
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
                self._stt_task = self._supervise("stt", self._stt_loop, restartable=False)
                self._turn_task = self._supervise("turn", self._turn_loop)
                if self._llm is not None:
                    if self._tts_factory is not None and self.settings.echo_enabled:
                        log.warning("tts_disabled", extra={"reason": "ECHO_ENABLED=true is a debug mode without TTS"})
                    elif self._tts_factory is not None:
                        await self._start_tts()
                    self._chunk_task = self._supervise("chunks", self._chunk_loop)
            self._audio_task = self._supervise("audio", self._audio_loop)
            self._fire(Event.START, "session_started")

    async def close(self) -> None:
        """Idempotent, orderly shutdown. Producers stop before consumers (audio -> STT -> turns -> LLM ->
        chunks -> TTS), every step is isolated so one failure cannot skip the rest, and `session_closed`
        (with the time spent in each state) is always logged."""
        if self._closed:
            return
        self._closed = True
        self._fire(Event.DISCONNECT, "session_closing")
        if self._turn_timer is not None:
            self._turn_timer.cancel()
        self._cancel_timers()
        for t in list(self._bg):
            t.cancel()

        async def step(name: str, coro) -> None:
            try:
                await coro
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("close_step_failed", extra={"step": name})

        await step("audio", self._cancel(self._audio_task))
        if self._stt is not None:
            await step("stt_close", self._stt.close())  # flushes, then its event stream ends with `closed`
        await step("stt_loop", self._cancel(self._stt_task))
        await step("turns", self._cancel(self._turn_task))
        await step("llm", self._cancel(self._llm_task))
        await step("chunks", self._cancel(self._chunk_task))
        self._discard_chunks()
        if self._stage is not None:
            self._stage.cancel("disconnect")
            await step("tts", self._stage.close())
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
        log.info("session_closed", extra={
            "duration_s": round(time.monotonic() - self._started_at, 3),
            "state_totals_ms": self.machine.totals(),
            "transitions": self.machine.transitions,
            "illegal_transitions": self.machine.illegal,
        })

    # ---- state machine glue ----
    def _fire(self, event: Event, reason: str = "", **context) -> Result:
        """Apply an event to the machine. On a real state change: re-arm the per-state timers and tell the browser."""
        res = self.machine.fire(event, reason, **context)
        if res.legal:
            if res.changed:
                self._cancel_timers()
                if res.to_state in (CState.LISTENING, CState.THINKING, CState.SPEAKING, CState.INTERRUPTED):
                    self._spawn(self._send_state(res.to_state.value), "state-msg")
            if res.to_state == CState.THINKING and event == Event.TURN_END:
                self._arm("thinking", self.settings.thinking_timeout_s, self._on_thinking_timeout)
            elif res.changed and res.to_state == CState.LISTENING:
                self._arm("listening", self.settings.listening_idle_log_s, self._on_listening_idle)
            elif res.changed and res.to_state == CState.SPEAKING:
                self._arm_speaking_timer()
            elif res.changed and res.to_state == CState.INTERRUPTED:
                self._arm("interrupt", self.settings.interrupt_clear_timeout_ms / 1000, self._on_interrupt_clear_timeout)
        return res

    def _spawn(self, coro, name: str) -> asyncio.Task:
        task = asyncio.get_running_loop().create_task(coro, name=f"{name}-{self.session_id}")
        self._bg.add(task)
        task.add_done_callback(self._bg.discard)
        return task

    def _arm(self, key: str, delay_s: float, fn, *args) -> None:
        self._disarm(key)
        if delay_s > 0 and not self._closed:
            self._timers[key] = asyncio.get_running_loop().call_later(delay_s, fn, *args)

    def _disarm(self, key: str) -> None:
        h = self._timers.pop(key, None)
        if h is not None:
            h.cancel()

    def _cancel_timers(self) -> None:
        for key in list(self._timers):
            self._disarm(key)

    # ---- per-state timeouts ----
    def _on_listening_idle(self) -> None:
        self._timers.pop("listening", None)
        if self.machine.state == CState.LISTENING:
            log.info("listening_long_silence", extra={"silent_s": round(self.machine.ms_in_state() / 1000, 1)})

    def _on_thinking_timeout(self) -> None:
        """No audio (or end of text-only answer) this long after the turn ended: say the fallback line."""
        self._timers.pop("thinking", None)
        if self.machine.state != CState.THINKING:
            return
        log.warning("thinking_timeout", extra={"after_s": round(self.machine.ms_in_state() / 1000, 1)})
        task = self._llm_task
        if task is not None and not task.done():
            if self._inflight_text is not None:
                self._conv.discard_last_user()  # the question was never answered
            self._merge_prefix = None
            self._inflight_text = None
            task.cancel()
        self._spawn(self._speak_fallback(task), "fallback")

    async def _speak_fallback(self, cancelled: asyncio.Task | None) -> None:
        if cancelled is not None:
            await asyncio.gather(cancelled, return_exceptions=True)  # its cancel handler resets chunks and the stage
        if self._closed or self.machine.state != CState.THINKING:
            return  # the user spoke in the meantime
        text = self.settings.llm_fallback_text
        self._discard_chunks()
        self._answer_id += 1
        aid = self._answer_id
        self._tts_done = self._pb_started = self._browser_playing = False
        self._spoken_chunks = [text]
        await self._send_assistant(text, final=True)
        if self._stage is None:
            self._fire(Event.TTS_FINISHED, "thinking_timeout_text_only")
            return
        self._stage.begin_answer(aid, _now_ms())
        self._chunk_q.put_nowait(Chunk(0, text, 0.0, aid))
        self._chunk_q.put_nowait(EndOfAnswer(1, aid))

    def _speaking_deadline_ms(self) -> float:
        end = self._stage.playback_end_ms if self._stage is not None else 0.0
        return (end if end > 0 else _now_ms()) + self.settings.speaking_margin_ms

    def _arm_speaking_timer(self) -> None:
        self._arm("speaking", max(0.0, self._speaking_deadline_ms() - _now_ms()) / 1000, self._on_speaking_timer)

    def _on_speaking_timer(self) -> None:
        """Hard cap on SPEAKING: the estimated end of the audio sent so far + a margin. Covers a lost
        `playback_ended` message and a TTS provider that stalls."""
        self._timers.pop("speaking", None)
        if self.machine.state != CState.SPEAKING:
            return
        if _now_ms() < self._speaking_deadline_ms() - 1:  # more audio was sent since: the cap moved
            self._arm_speaking_timer()
            return
        log.warning("speaking_timeout", extra={
            "tts_done": self._tts_done, "playback_started_seen": self._pb_started,
            "browser_playing": self._browser_playing,
        })
        if not self._tts_done and self._stage is not None:
            self._stage.cancel("speaking_timeout")  # the provider stalled: stop it and clear the browser
        self._fire(Event.PLAYBACK_ENDED, "safety_timeout")

    # ---- playback truth: what the browser reports ----
    def _on_playback_started(self) -> None:
        self._browser_playing = True
        self._pb_started = True
        self._disarm("settle")  # more audio is playing: not finished after all

    def _on_playback_ended(self) -> None:
        self._browser_playing = False
        if self.machine.state == CState.INTERRUPTED:  # the browser confirms its queue was cleared
            self._fire(Event.PLAYBACK_ENDED, "browser_cleared")
            return
        self._maybe_playback_complete("browser_playback_ended")

    def _on_interrupt_clear_timeout(self) -> None:
        self._timers.pop("interrupt", None)
        if self.machine.state == CState.INTERRUPTED:  # no confirmation from the browser: carry on anyway
            self._fire(Event.PLAYBACK_ENDED, "clear_timeout")

    # ---- barge-in ----
    def _heard_text(self) -> str:
        """The part of the current answer the user has probably heard, cut at a word boundary."""
        if self._stage is None:
            return ""
        heard, sent = self._stage.heard_chars()
        text = " ".join(self._spoken_chunks)
        if sent <= 0 or heard <= 0:
            return ""
        cut = min(len(text), int(len(text) * heard / sent))
        if cut >= len(text):
            return text
        head = text[:cut]
        if not text[cut].isspace():  # mid-word: back up to the last whole word
            head = head.rsplit(None, 1)[0] if len(head.split()) > 1 else ""
        return head.strip()

    def _try_barge_in(self, reason: str) -> bool:
        """The user is speaking over the agent. Returns True if the agent was interrupted."""
        if self._llm is None or self._stage is None or not self.machine.can(Event.USER_BARGE_IN):
            return False
        heard = self._heard_text()  # measure BEFORE cancelling: cancelling forgets the answer
        self._fire(Event.USER_BARGE_IN, reason, heard_chars=len(heard))
        self._interrupt_answer(heard)
        return True

    def _interrupt_answer(self, heard: str) -> None:
        """Stop generating and speaking; keep in the history only what the user heard."""
        task = self._llm_task
        streaming = task is not None and not task.done() and self._inflight_text is not None
        msgs = self._conv.messages
        if streaming:  # the answer was still being generated: its text is not in the history yet
            question = self._inflight_text
            self._inflight_text = None
            if heard:
                self._conv.add_assistant(f"{heard} {INTERRUPTED_MARK}")
            else:  # nothing audible: treat it like cancel-and-merge, the question is asked again with the next words
                self._conv.discard_last_user()
                self._merge_prefix = question
            self._interrupt_heard = heard
            self._cancel_mode = "barge_in"
            task.cancel()  # its cancel handler tells the browser
        else:  # the answer is complete and already in the history as the last assistant message
            if msgs and msgs[-1]["role"] == "assistant":
                if heard:
                    msgs[-1]["content"] = f"{heard} {INTERRUPTED_MARK}"
                else:
                    msgs.pop()
                    self._merge_prefix = self._conv.discard_last_user()
            self._spawn(self._send_interrupted(heard), "interrupted-msg")
        self._discard_chunks()
        self._stage.cancel("barge_in")  # clear_audio to the browser + provider cancel
        log.info("barge_in", extra={"heard_chars": len(heard), "streaming": streaming})

    async def _send_interrupted(self, heard: str) -> None:
        with contextlib.suppress(Exception):
            await self._send_text(Interrupted(heard=heard).model_dump_json())

    def _maybe_playback_complete(self, why: str) -> None:
        """Leave SPEAKING only when every audio frame was sent AND the browser says its queue drained.
        (The queue also drains briefly between sentences; that alone must not end SPEAKING.)"""
        if self.machine.state != CState.SPEAKING or not (self._tts_done and self._pb_started) or self._browser_playing:
            return
        # Wait a moment: a late frame may have restarted playback while this message was in flight.
        self._arm("settle", self.settings.playback_settle_ms / 1000, self._complete_playback, why)

    def _complete_playback(self, why: str) -> None:
        self._timers.pop("settle", None)
        if self.machine.state == CState.SPEAKING and self._tts_done and not self._browser_playing:
            self._fire(Event.PLAYBACK_ENDED, why)

    def _on_tts_outcome(self, outcome: str) -> None:
        """TTS stage: the current answer has no more audio coming (sync callback)."""
        if outcome == "cancelled":
            return  # the session itself cancelled it; the state already moved
        if self.machine.state == CState.THINKING:  # nothing was ever audible: back to listening
            self._fire(Event.TTS_FINISHED, outcome)
        elif self.machine.state == CState.SPEAKING:
            self._tts_done = True
            self._fire(Event.TTS_FINISHED, outcome)  # stays SPEAKING until the browser has played it
            self._maybe_playback_complete("tts_finished")

    async def _on_first_audio(self) -> None:
        self._fire(Event.FIRST_AUDIO_READY, "first_audio_sent")

    # ---- supervision ----
    def _supervise(self, name: str, factory, restartable: bool = True) -> asyncio.Task:
        return asyncio.create_task(self._guard(name, factory, restartable), name=f"{name}-{self.session_id}")

    async def _guard(self, name: str, factory, restartable: bool) -> None:
        """Run a stage loop; if it crashes, log it, go to the safe state, tell the browser, restart it (bounded)."""
        while True:
            try:
                await factory()
                return
            except asyncio.CancelledError:
                raise
            except Exception:
                if self._closed:
                    return
                log.exception("stage_crashed", extra={"stage": name})
                await self._on_stage_crash(name)
                n = self._restarts[name] = self._restarts.get(name, 0) + 1
                if not restartable or n > self.settings.stage_max_restarts:
                    log.error("stage_gave_up", extra={"stage": name, "restarts": n - 1})
                    return
                log.warning("stage_restarted", extra={"stage": name, "attempt": n})

    async def _on_stage_crash(self, name: str) -> None:
        if name == "stt":
            self._stt_dead = True
        self._fire(Event.ERROR, f"{name}_crashed")  # -> LISTENING, the safe state
        if self._stage is not None and name != "tts":
            self._stage.cancel("stage_crash")  # never leave half an answer playing
        with contextlib.suppress(Exception):
            await self._send_text(Error(
                code="stage_failed", message=f"The {name} part of the agent had a problem; trying to carry on."
            ).model_dump_json())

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
        elif isinstance(msg, PlaybackStarted):
            log.info("browser_playback_started")
            self._on_playback_started()
        elif isinstance(msg, PlaybackEnded):
            log.info("browser_playback_ended")
            self._on_playback_ended()
        elif isinstance(msg, BargeInHint):
            if self.settings.barge_in_enabled and self.settings.barge_in_browser_hint:
                if not self._try_barge_in("browser_hint"):
                    log.info("barge_in_hint_ignored", extra={"state": self.machine.state.value})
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
                raise  # a real bug: the supervisor logs it, tells the browser and restarts the loop
            log.info("audio_loop_stopped_socket_closed")  # Starlette raises RuntimeError when sending on a closed socket

    async def _on_vad_event(self, ev: VadEvent) -> None:
        fields = {"onset_ms": round(ev.t_ms), "detected_ms": round(ev.detected_ms)}
        if ev.kind == "speech_start":
            backlog = self._preroll.on_speech_start()  # pre-roll + speech so far
            log.info("speech_start", extra={**fields, "buffered_ms": len(backlog) // BYTES_PER_MS})
            await self._send_text(Vad(speaking=True).model_dump_json())
            if self._llm is not None:
                if self.machine.state == CState.SPEAKING:
                    # No barge-in yet (Phase 9): the agent would hear itself. Ignore this speech.
                    # Possibly an interruption: the `barge_in` event (sustained speech) decides. Until then
                    # it is treated as the agent's own voice and ignored.
                    self._fire(Event.SPEECH_START, "possible_barge_in" if self.settings.barge_in_enabled else "ignored_barge_in_off")
                    log.info("ignored_while_speaking", extra={"what": "speech_start"})
                else:
                    self._cancel_llm_for_new_speech()  # the user is talking again: drop the pending answer
                    if self._stage is not None:
                        self._stage.cancel("new_speech")  # text already sent to TTS, no audio yet
                    self._fire(Event.SPEECH_START, "user_speaking")
            if self._stt is not None:
                if not self._turn.active:
                    self._turn_started_ms = _now_ms()  # a new burst begins (a merged one keeps its first start)
                if self._gate.on_speech_start(self._audio_ms):
                    await self._stt_send(backlog)  # gate was closed: start with the pre-roll
                self._dispatch_turn(self._turn.on_speech_start(_now_ms()))
        elif ev.kind == "barge_in":
            log.info("barge_in_speech", extra=fields)
            if self.settings.barge_in_enabled:
                self._try_barge_in("vad")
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
                self._turn_q.put_nowait((ev, self._turn_started_ms))
            elif isinstance(ev, LateTranscript):
                log.warning("late_transcript_dropped", extra={"chars": len(ev.text)})
            elif isinstance(ev, EmptyTurn):
                if self._began_while_speaking(self._turn_started_ms):  # nothing to resume
                    pass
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
            turn, started_ms = await self._turn_q.get()
            extra = {
                "turn": turn.turn_index, "reason": turn.reason,
                "speech_end_to_final_ms": round(turn.speech_end_to_final_ms),
            }
            if self.settings.log_transcripts:
                extra["text"] = turn.text
            log.info("turn_end", extra=extra)
            if self._began_while_speaking(started_ms):
                # the agent's own voice (or the user talking over it): do not start a new answer from it
                if self.machine.state == CState.SPEAKING:
                    self._fire(Event.TURN_END, "ignored_not_a_barge_in")
                log.info("ignored_while_speaking", extra={"what": "turn", "chars": len(turn.text)})
                continue
            self._begin_llm_turn(turn.text)

    def _began_while_speaking(self, started_ms: float) -> bool:
        """Did this speech burst start while the agent was speaking? (State-derived: no separate flag.)"""
        if self._llm is None:
            return False
        if self.machine.state == CState.SPEAKING:
            return True
        # It began while the agent spoke; it is an echo/noise burst unless it went on to interrupt the agent.
        return self.machine.was_speaking_at(started_ms) and not self.machine.interrupted_since(started_ms)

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
        if self.machine.state == CState.SPEAKING:
            log.info("ignored_while_speaking", extra={"what": "begin_turn"})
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
        self._fire(Event.TURN_END, "answer_started")
        self._llm_task = asyncio.create_task(self._llm_main(text), name=f"llm-{self.session_id}")

    async def _llm_main(self, text: str) -> None:
        """Supervisor for one answer: a crash here must not take the session down."""
        try:
            await self._run_llm_turn(text)
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("stage_crashed", extra={"stage": "llm"})
            await self._on_stage_crash("llm")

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
        self._tts_done = self._pb_started = self._browser_playing = False  # playback truth is per answer
        self._spoken_chunks = []
        if self._stage is not None:
            self._stage.begin_answer(aid, self._turn_end_ms)
        timing = {"first_delta_ms": None, "count": 0, "answer_id": aid}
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
            if self._cancel_mode == "barge_in":  # the user interrupted: keep what was said, mark where it was cut
                self._cancel_mode = None
                heard, self._interrupt_heard = self._interrupt_heard, ""
                with contextlib.suppress(Exception):
                    if answer:
                        await self._send_assistant(answer, final=True)
                    await self._send_text(Interrupted(heard=heard).model_dump_json())
                raise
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
        if self._stage is None and self.machine.state == CState.THINKING:
            self._fire(Event.TTS_FINISHED, "text_only")  # with TTS, the stage / browser end the answer instead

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
                if item.answer_id == self._answer_id:
                    self._spoken_chunks.append(item.text)
                await self._stage.speak(item.answer_id, item.text)

    # ---- TTS stage ----
    async def _start_tts(self) -> None:
        stage = TTSStage(
            self._tts_factory(),
            send_audio=self._send_bytes,
            send_text=self._send_text,
            on_speaking=self._on_first_audio,
            on_listening=self._noop,  # the browser's playback_ended (or the safety timer) ends SPEAKING now
            max_chars=self.settings.tts_max_chars_per_session,
            on_finished=self._on_tts_outcome,
        )
        await stage.start()  # pre-connects the TTS socket while the user is still silent
        self._stage = stage
        if stage._loop_task is not None:
            stage._loop_task.add_done_callback(self._on_tts_loop_done)
        await self._send_text(AudioFormat(sample_rate=stage.sample_rate).model_dump_json())
        await self._send_text(Features(
            barge_in=self.settings.barge_in_enabled,
            browser_hint=self.settings.barge_in_enabled and self.settings.barge_in_browser_hint,
        ).model_dump_json())

    @staticmethod
    async def _noop() -> None:
        return None

    def _on_tts_loop_done(self, task: asyncio.Task) -> None:
        """The TTS event loop only ends when the provider is closed. If that happens while the session is
        alive, the voice is gone: say so, go to the safe state, and carry on with text."""
        if self._closed or task.cancelled():
            return
        log.error("stage_crashed", extra={"stage": "tts", "detail": repr(task.exception()) if task.exception() else "ended"})
        self._spawn(self._on_stage_crash("tts"), "tts-crash")
