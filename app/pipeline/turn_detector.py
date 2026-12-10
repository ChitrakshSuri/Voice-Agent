"""Decides when the user's TURN is over. Pure logic: no network, no asyncio, no clock.

A turn ends when BOTH are true:
  1. our VAD reported end of speech (silence >= min_silence_ms has passed), and
  2. the STT has settled: it delivered the final transcript for that speech
     (a final flagged speech_final / from_finalize, or an UtteranceEnd event).
If (2) takes longer than `stt_timeout_ms` after (1), the turn ends anyway with what we have,
so a slow STT can never hang the conversation.

If the user starts speaking again before the turn ends, the new speech MERGES into the same turn.
Empty transcripts are ignored; a turn with no words ends with an EmptyTurn event (no TurnEnd).

All `now_ms` arguments come from the caller (one consistent clock), which keeps this testable.
"""
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class TurnEnd:
    text: str
    reason: Literal["final", "timeout"]
    speech_end_to_final_ms: float  # latency metric: VAD end of speech -> transcript complete
    turn_index: int


@dataclass(frozen=True)
class LateTranscript:
    """Words that arrived after their turn had already ended (dropped, but reported)."""
    text: str


@dataclass(frozen=True)
class EmptyTurn:
    """The turn ended but nobody said anything (noise, cough, false VAD trigger)."""


TurnEvent = TurnEnd | LateTranscript | EmptyTurn


class TurnDetector:
    def __init__(self, stt_timeout_ms: float = 1500) -> None:
        self.stt_timeout_ms = stt_timeout_ms
        self.turn_count = 0
        self._reset()

    def _reset(self) -> None:
        self._active = False  # a turn has begun (speech started) and not yet ended
        self._speaking = False
        self._speech_end_at: float | None = None
        self._settled = False  # STT has delivered everything it heard so far
        self._finals: list[str] = []
        self._interim = ""

    @property
    def active(self) -> bool:
        """A turn has begun (the user started speaking) and has not ended yet."""
        return self._active

    @property
    def deadline_ms(self) -> float | None:
        """When tick() should next be called (timeout fallback), or None if nothing is pending."""
        if self._active and not self._speaking and self._speech_end_at is not None:
            return self._speech_end_at + self.stt_timeout_ms
        return None

    # ---- VAD inputs ----
    def on_speech_start(self, now_ms: float) -> list[TurnEvent]:
        self._active = True  # keeps any finals already collected: merge into the same turn
        self._speaking = True
        self._speech_end_at = None
        self._settled = False  # new speech: we are waiting for new words again
        return []

    def on_speech_end(self, now_ms: float) -> list[TurnEvent]:
        if not self._active:
            return []
        self._speaking = False
        self._speech_end_at = now_ms
        return self._maybe_finish(now_ms)

    # ---- STT inputs ----
    def on_interim(self, text: str, now_ms: float) -> list[TurnEvent]:
        text = text.strip()
        if not text or not self._active:
            return []
        self._interim = text
        self._settled = False
        return []

    def on_final(self, text: str, now_ms: float, speech_final: bool = False,
                 from_finalize: bool = False) -> list[TurnEvent]:
        text = text.strip()
        if not self._active:
            return [LateTranscript(text)] if text else []
        if text:
            self._finals.append(text)
            self._settled = False
        self._interim = ""
        if speech_final or from_finalize:
            self._settled = True
        return self._maybe_finish(now_ms)

    def on_utterance_end(self, now_ms: float) -> list[TurnEvent]:
        if not self._active:
            return []
        self._settled = True
        return self._maybe_finish(now_ms)

    # ---- timeout ----
    def tick(self, now_ms: float) -> list[TurnEvent]:
        deadline = self.deadline_ms
        if deadline is not None and now_ms >= deadline:
            return self._finish(now_ms, "timeout")
        return []

    # ---- internals ----
    def _maybe_finish(self, now_ms: float) -> list[TurnEvent]:
        if not self._speaking and self._speech_end_at is not None and self._settled:
            return self._finish(now_ms, "final")
        return []

    def _finish(self, now_ms: float, reason: Literal["final", "timeout"]) -> list[TurnEvent]:
        parts = self._finals + ([self._interim] if self._interim else [])
        text = " ".join(parts).strip()
        latency = now_ms - (self._speech_end_at if self._speech_end_at is not None else now_ms)
        self._reset()
        if not text:
            return [EmptyTurn()]  # nothing was said (noise / false VAD trigger): no turn
        self.turn_count += 1
        return [TurnEnd(text, reason, latency, self.turn_count)]
