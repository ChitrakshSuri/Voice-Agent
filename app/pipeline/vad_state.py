"""Speech/silence state machine. Pure logic: probabilities + timestamps in, events out.

It knows nothing about audio, models or I/O, so it is tested with fake probability lists.

Two thresholds give HYSTERESIS: a chunk must reach `activation_threshold` to start a
speech streak, but once speaking it only counts as silence when it falls below the lower
`deactivation_threshold`. This stops flicker when the probability hovers around one value.

Three events, each driven by its own setting so later phases can use them independently:
  speech_start  speech continuously >= min_speech_ms      (turn-level; ignores clicks)
  barge_in      speech continuously >= barge_in_min_speech_ms  (user interrupting the agent)
  speech_end    silence >= min_silence_ms after speech    (end of turn)

All times are milliseconds on the audio clock (position in the stream), not wall-clock.
"""
from dataclasses import dataclass
from typing import Literal

EventKind = Literal["speech_start", "barge_in", "speech_end"]


@dataclass(frozen=True)
class VadConfig:
    activation_threshold: float = 0.5
    deactivation_threshold: float = 0.35
    min_speech_ms: float = 150
    min_silence_ms: float = 500
    barge_in_min_speech_ms: float = 200
    chunk_ms: float = 32  # 512 samples at 16 kHz

    def __post_init__(self) -> None:
        if not 0 < self.deactivation_threshold <= self.activation_threshold <= 1:
            raise ValueError("need 0 < deactivation_threshold <= activation_threshold <= 1")
        if min(self.min_speech_ms, self.min_silence_ms, self.barge_in_min_speech_ms) < 0:
            raise ValueError("durations must be >= 0")


@dataclass(frozen=True)
class VadEvent:
    kind: EventKind
    t_ms: float  # speech_start/barge_in: when the speech began. speech_end: when speech stopped.
    detected_ms: float  # audio-clock time at which the event was emitted (>= t_ms)
    duration_ms: float = 0.0  # speech_end only: length of the speech (excluding trailing silence)


class VadStateMachine:
    def __init__(self, config: VadConfig | None = None) -> None:
        self.cfg = config or VadConfig()
        self.reset()

    def reset(self) -> None:
        self._streak_start: float | None = None  # start of the current unbroken run of speech
        self._barge_in_sent = False
        self._in_speech = False  # a confirmed speech segment is open
        self._segment_start = 0.0
        self._silence_start: float | None = None

    @property
    def in_speech(self) -> bool:
        return self._in_speech

    def update(self, prob: float, t_ms: float) -> list[VadEvent]:
        """Feed one chunk's speech probability. `t_ms` is the END time of that chunk."""
        cfg = self.cfg
        chunk_start = t_ms - cfg.chunk_ms
        events: list[VadEvent] = []

        # Hysteresis: the bar to count as speech is lower while a streak is already running.
        threshold = cfg.deactivation_threshold if self._streak_start is not None else cfg.activation_threshold

        if prob >= threshold:
            if self._streak_start is None:
                self._streak_start = chunk_start
                self._barge_in_sent = False
            self._silence_start = None
            streak_ms = t_ms - self._streak_start

            if not self._barge_in_sent and streak_ms >= cfg.barge_in_min_speech_ms:
                self._barge_in_sent = True
                events.append(VadEvent("barge_in", self._streak_start, t_ms))
            if not self._in_speech and streak_ms >= cfg.min_speech_ms:
                self._in_speech = True
                self._segment_start = self._streak_start
                events.append(VadEvent("speech_start", self._segment_start, t_ms))
        else:
            self._streak_start = None  # a dip below the threshold breaks the streak
            if self._in_speech:
                if self._silence_start is None:
                    self._silence_start = chunk_start
                if t_ms - self._silence_start >= cfg.min_silence_ms:
                    events.append(
                        VadEvent("speech_end", self._silence_start, t_ms,
                                 duration_ms=self._silence_start - self._segment_start)
                    )
                    self._in_speech = False
                    self._silence_start = None
        return events
