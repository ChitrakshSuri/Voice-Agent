"""Speech output stage: sentence chunks -> TTS provider -> audio frames to the browser.

Owns everything between "a chunk of text is ready" and "the browser plays it":
  * forwards chunks to the TTS provider in order, enforces the per-session character budget
  * forwards the provider's audio to the browser as binary frames, tells it to speak/listen
  * cancel (new speech / disconnect): provider cancel + `clear_audio` so playback stops at once
  * per-answer metrics (the key one: turn_end -> first audio sent to the browser)
  * an ESTIMATE of when the browser finishes playing (audio is generated faster than realtime and
    queued in the browser), which drives `is_speaking()` until real barge-in exists (Phase 9)
  * if TTS fails: the text is already on screen, the browser gets an error message, the session lives on
"""
import asyncio
import contextlib
import time
from dataclasses import dataclass
from typing import Awaitable, Callable

from app.protocol import ClearAudio, Error
from app.providers.tts_base import TTSEvent, TTSProvider
from app.utils.logging import get_logger

log = get_logger("tts.stage")

FALLBACK_CHARS_PER_S = 15.0  # speech rate used to estimate what was heard while the TTS is still generating
PLAYBACK_LEAD_MS = 60.0  # the browser player starts a fresh queue this long after the first chunk arrives
SPEAKING_MARGIN_MS = 350.0  # still "speaking" this long after the estimated end of playback


def _now_ms() -> float:
    return time.monotonic() * 1000


@dataclass
class AnswerMetrics:
    answer_id: int
    turn_end_ms: float
    first_delta_ms: float | None = None  # first LLM delta
    first_chunk_ms: float | None = None  # first chunk handed to the TTS provider
    first_audio_rx_ms: float | None = None  # first audio byte from the TTS provider
    first_audio_sent_ms: float | None = None  # first audio frame written to the browser socket
    chunks: int = 0
    chars: int = 0
    audio_bytes: int = 0
    ended: bool = False  # end_of_answer received (the LLM finished)
    failed: bool = False
    finished: bool = False  # metrics logged, listening scheduled


class TTSStage:
    def __init__(
        self,
        tts: TTSProvider,
        send_audio: Callable[[bytes], Awaitable[None]],
        send_text: Callable[[str], Awaitable[None]],
        on_speaking: Callable[[], Awaitable[None]],
        on_listening: Callable[[], Awaitable[None]],
        max_chars: int = 0,
        on_finished: Callable[[str], None] | None = None,
        metrics_hook: Callable[[str, int], None] | None = None,
    ) -> None:
        self.tts = tts
        self._send_audio, self._send_text = send_audio, send_text
        self._on_speaking, self._on_listening = on_speaking, on_listening
        self.max_chars = max_chars  # 0 = unlimited
        self._hook = metrics_hook  # sync, cheap: (event name, generation id); must never raise
        self._on_finished = on_finished  # sync; outcome: completed | no_audio | tts_failed | cancelled
        self.answer_id = 0
        self._cur: AnswerMetrics | None = None
        self._play_end_ms = 0.0  # estimated moment the browser finishes playing what it has queued
        self._producing = False  # audio of the current answer has started and is not finished
        self._audio_sent = False
        self.dead = False  # TTS gave up for the session (bad key, unreachable, budget used)
        self.chars_total = 0
        self.audio_s_total = 0.0
        self._loop_task: asyncio.Task | None = None
        self._cancel_task: asyncio.Task | None = None
        self._listen_handle: asyncio.TimerHandle | None = None
        self._tasks: set[asyncio.Task] = set()

    @property
    def sample_rate(self) -> int:
        return self.tts.sample_rate

    # ---- lifecycle ----
    async def start(self) -> None:
        await self.tts.start()
        self._loop_task = asyncio.create_task(self._event_loop(), name="tts-events")

    async def close(self) -> None:
        self._cancel_listen_timer()
        await self.tts.close()  # ends its event stream with `closed`
        for t in [self._loop_task, self._cancel_task, *self._tasks]:
            if t is not None:
                t.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await t

    # ---- answer lifecycle (called by the session) ----
    def begin_answer(self, answer_id: int, turn_end_ms: float) -> None:
        if self._cur is not None and not self._cur.finished:
            self.cancel("superseded")  # a new answer starts while an older one is still unfinished
        self.answer_id = answer_id
        self._cur = AnswerMetrics(answer_id, turn_end_ms)
        self._producing = False
        self._audio_sent = False
        self._cancel_listen_timer()

    def note_first_delta(self, answer_id: int) -> None:
        if self._cur and self._cur.answer_id == answer_id and self._cur.first_delta_ms is None:
            self._cur.first_delta_ms = _now_ms()

    async def speak(self, answer_id: int, text: str) -> None:
        m = self._cur
        if m is None or answer_id != self.answer_id or m.failed or self.dead:
            return
        if self._cancel_task is not None and not self._cancel_task.done():
            await self._cancel_task  # never send new text before the previous answer was cancelled
        if self.max_chars > 0 and self.chars_total + len(text) > self.max_chars:
            self.dead = True
            log.warning("tts_char_limit_reached", extra={"limit": self.max_chars, "used": self.chars_total})
            m.failed = True
            await self._tell_browser("tts_char_limit", "Voice output limit for this session reached; replies continue as text.")
            return
        self.chars_total += len(text)
        m.chars += len(text)
        m.chunks += 1
        if m.first_chunk_ms is None:
            m.first_chunk_ms = _now_ms()
            self._emit("tts_first_request", m.answer_id)
        await self.tts.speak(text)

    async def end_of_answer(self, answer_id: int) -> None:
        m = self._cur
        if m is None or answer_id != self.answer_id:
            return
        m.ended = True
        if m.failed or self.dead or m.chunks == 0:
            self._finish("tts_failed" if m.failed else "no_audio")  # nothing (more) will come from the provider
            return
        await self.tts.end_of_answer()  # the provider answers with `done` when all audio was delivered

    def cancel(self, reason: str) -> None:
        """Stop speaking NOW. Synchronous start so a caller in sync code (VAD event) cannot be raced:
        state is invalidated immediately, the provider cancel and clear_audio run right after."""
        m = self._cur
        playing = _now_ms() < self._play_end_ms
        if (m is None or m.finished) and not playing:
            return  # nothing is being produced or played
        cancelled_gen = self.answer_id  # the generation being cancelled (answer_id moves on below)
        self._emit("tts_cancel_start", cancelled_gen)
        had_audio = self._audio_sent or playing
        if m is not None and not m.finished:
            self._finish("cancelled", schedule_listening=False, reason=reason)
        self._cur = None
        self.answer_id += 1  # anything in flight for the old answer is now ignored
        self._producing = False
        self._audio_sent = False
        self._play_end_ms = 0.0
        self._cancel_listen_timer()
        self._cancel_task = asyncio.get_running_loop().create_task(self._do_cancel(had_audio, cancelled_gen))

    async def _do_cancel(self, had_audio: bool, generation_id: int) -> None:
        if had_audio:
            with contextlib.suppress(Exception):
                # the browser drops its queue AND rejects any later chunk of this (or an older) generation
                await self._send_text(ClearAudio(generation_id=generation_id).model_dump_json())
        with contextlib.suppress(Exception):
            await self.tts.cancel()
        self._emit("tts_cancel_done", generation_id)

    def _emit(self, name: str, generation_id: int) -> None:
        if self._hook is not None:
            try:
                self._hook(name, generation_id)
            except Exception:  # metrics must never break the voice path
                log.exception("metrics_hook_failed", extra={"hook": name})

    # ---- state the session reads ----
    @property
    def playback_end_ms(self) -> float:
        """Estimated moment (monotonic ms) the browser finishes playing the audio sent so far."""
        return self._play_end_ms

    @property
    def in_flight(self) -> bool:
        """An answer exists whose audio has not started (synthesizing) or has not finished."""
        return self._cur is not None and not self._cur.finished

    def heard_chars(self, played_ms: float | None = None) -> tuple[int, int]:
        """(characters of the answer the user has probably heard so far, characters sent to the TTS).
        An ESTIMATE from wall-clock playback time: audio plays at real time from the first frame.
        Call BEFORE cancel(): cancelling forgets the answer."""
        m = self._cur
        if m is None:
            return 0, 0
        if m.first_audio_sent_ms is None or m.audio_bytes == 0:
            return 0, m.chars
        audio_ms = m.audio_bytes / 2 / self.tts.sample_rate * 1000
        if played_ms is None:  # no browser report: estimate from wall-clock playback time
            played_ms = _now_ms() - m.first_audio_sent_ms - PLAYBACK_LEAD_MS
        played_ms = max(0.0, min(audio_ms, played_ms))
        if m.finished and not m.failed:  # all audio exists: chars per ms of THIS answer is known
            return int(m.chars * played_ms / audio_ms), m.chars
        return min(m.chars, int(played_ms / 1000 * FALLBACK_CHARS_PER_S)), m.chars

    def is_speaking(self) -> bool:
        """Audio of the current answer is being produced, or the browser is (estimated to be) still playing it."""
        if self._producing:
            return True
        return _now_ms() < self._play_end_ms + SPEAKING_MARGIN_MS

    def has_started_audio(self) -> bool:
        return self._audio_sent

    # ---- provider events ----
    async def _event_loop(self) -> None:
        async for ev in self.tts.events():
            try:
                await self._on_event(ev)
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("tts_event_crashed")

    async def _on_event(self, ev: TTSEvent) -> None:
        m = self._cur
        if ev.kind == "audio":
            if m is None or m.failed:
                self._emit("stale_audio", self.answer_id)  # audio of a cancelled/failed answer: dropped here
                return
            now = _now_ms()
            if m.first_audio_rx_ms is None:
                m.first_audio_rx_ms = now
                self._emit("tts_first_audio_rx", m.answer_id)
            m.audio_bytes += len(ev.audio)
            ms = len(ev.audio) / 2 / self.tts.sample_rate * 1000
            self.audio_s_total += ms / 1000
            self._play_end_ms = max(self._play_end_ms, now + PLAYBACK_LEAD_MS) + ms
            self._producing = True
            self._emit("tts_last_audio", m.answer_id)
            await self._send_audio(ev.audio)
            if m.first_audio_sent_ms is None:
                m.first_audio_sent_ms = _now_ms()
                self._emit("tts_first_audio_sent", m.answer_id)
                self._audio_sent = True
                await self._on_speaking()
        elif ev.kind == "done":
            if m is not None and not m.finished:
                self._producing = False
                self._finish("completed")
        elif ev.kind == "error":
            if ev.fatal:
                self.dead = True
            if m is not None and not m.failed and not m.finished:
                m.failed = True
                self._producing = False
                await self._tell_browser(
                    "tts_unavailable" if ev.fatal else "tts_failed",
                    "Voice output is unavailable; replies continue as text." if ev.fatal
                    else "Voice output failed for this reply; showing text only.",
                )
                if m.ended:  # the LLM already finished: nothing else will end this answer
                    self._finish("tts_failed")
            elif ev.fatal:
                await self._tell_browser("tts_unavailable", "Voice output is unavailable; replies continue as text.")

    async def _tell_browser(self, code: str, message: str) -> None:
        with contextlib.suppress(Exception):
            await self._send_text(Error(code=code, message=message).model_dump_json())

    # ---- finishing an answer ----
    def _finish(self, outcome: str, schedule_listening: bool = True, reason: str = "") -> None:
        m = self._cur
        if m is None or m.finished:
            return
        m.finished = True

        def delta(a: float | None, b: float | None) -> float | None:
            return round(a - b, 1) if a is not None and b is not None else None

        log.info("turn_metrics", extra={
            "answer_id": m.answer_id, "outcome": outcome, "reason": reason,
            "turn_end_to_first_llm_delta_ms": delta(m.first_delta_ms, m.turn_end_ms),
            "first_chunk_to_first_audio_ms": delta(m.first_audio_rx_ms, m.first_chunk_ms),
            "turn_end_to_first_audio_sent_ms": delta(m.first_audio_sent_ms, m.turn_end_ms),  # the key number
            "audio_s": round(m.audio_bytes / 2 / self.tts.sample_rate, 2),
            "tts_chars": m.chars, "chunks": m.chunks,
        })
        if self._on_finished is not None:
            try:
                self._on_finished(outcome)
            except Exception:
                log.exception("on_finished_failed")
        if schedule_listening:
            # `listening` when the browser has (estimated) finished playing: audio is queued there
            delay_s = max(0.0, self._play_end_ms - _now_ms()) / 1000
            aid = m.answer_id
            self._listen_handle = asyncio.get_running_loop().call_later(delay_s, self._spawn_listening, aid)

    def _spawn_listening(self, answer_id: int) -> None:
        self._listen_handle = None
        if answer_id != self.answer_id:
            return  # a newer answer (or a cancel) took over
        self._producing = False
        task = asyncio.get_running_loop().create_task(self._on_listening())
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    def _cancel_listen_timer(self) -> None:
        if self._listen_handle is not None:
            self._listen_handle.cancel()
            self._listen_handle = None
