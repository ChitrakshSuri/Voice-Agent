"""The conversation state machine: the single source of truth for "what is the agent doing right now".

Pure logic: no network, no asyncio. It owns the transition TABLE, validates events against it, logs every
transition and keeps per-state time totals. It never raises on an illegal event: it logs it with full
context (`illegal_transition`) and stays where it is, so a bug or a race can never crash a session.

                 start            speech_start / turn_end
        IDLE ----------> LISTENING <------------------------+
                           |  ^  \\ turn_end                  |
                           |  |   v                         |
           speech_start    |  |  THINKING --first_audio_ready--> SPEAKING --playback_ended--> LISTENING
           (cancel+merge)  |  +--(speech_start)--+                 |
                           |                     tts_finished      +--user_barge_in--> INTERRUPTED
                           +<-- tts_finished (no audio) ----+         (only if BARGE_IN_ENABLED)
        any state --disconnect--> CLOSED

Log fields: `state_transition` carries from, to, trigger (the event; the JSON key "event" is already the
log line's own name), reason, changed and ms_in_prev_state.

Events (who fires them):
  start              Session, once the pipeline is up
  speech_start       VAD: the user began speaking
  turn_end           turn detector: the user finished; the agent starts answering
  first_audio_ready  TTS stage: the first audio frame of the answer was sent to the browser
  tts_finished       TTS stage: no more audio will come for this answer (or the answer ended with no audio)
  playback_ended     Session: the browser finished playing the answer (or the safety timeout fired)
  user_barge_in      Session: the user spoke over the agent (illegal unless BARGE_IN_ENABLED; Phase 9)
  error              Session: a stage task crashed; go to the safe state
  disconnect         Session: the socket closed
"""
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable

from app.utils.logging import get_logger

log = get_logger("conversation_state")


class State(str, Enum):
    IDLE = "idle"
    LISTENING = "listening"
    THINKING = "thinking"
    SPEAKING = "speaking"
    INTERRUPTED = "interrupted"
    CLOSED = "closed"


class Event(str, Enum):
    START = "start"
    SPEECH_START = "speech_start"
    TURN_END = "turn_end"
    FIRST_AUDIO_READY = "first_audio_ready"
    TTS_FINISHED = "tts_finished"
    PLAYBACK_ENDED = "playback_ended"
    USER_BARGE_IN = "user_barge_in"
    ERROR = "error"
    DISCONNECT = "disconnect"


S, E = State, Event

# Every legal (state, event) -> new state. Anything not listed here is illegal: logged and ignored.
# Same-state entries are legal "no change" events that are worth a log line (e.g. speech ignored while speaking).
TRANSITIONS: dict[tuple[State, Event], State] = {
    (S.IDLE, E.START): S.LISTENING,
    (S.IDLE, E.DISCONNECT): S.CLOSED,

    (S.LISTENING, E.SPEECH_START): S.LISTENING,
    (S.LISTENING, E.TURN_END): S.THINKING,
    (S.LISTENING, E.ERROR): S.LISTENING,
    (S.LISTENING, E.DISCONNECT): S.CLOSED,

    (S.THINKING, E.SPEECH_START): S.LISTENING,       # the user talks again: cancel-and-merge
    (S.THINKING, E.TURN_END): S.THINKING,            # a resumed/merged question restarts the answer
    (S.THINKING, E.FIRST_AUDIO_READY): S.SPEAKING,
    (S.THINKING, E.TTS_FINISHED): S.LISTENING,       # answer finished without any audio (text only / TTS failed)
    (S.THINKING, E.ERROR): S.LISTENING,
    (S.THINKING, E.DISCONNECT): S.CLOSED,

    (S.SPEAKING, E.SPEECH_START): S.SPEAKING,        # barge-in is off: ignored (the agent would hear itself)
    (S.SPEAKING, E.TURN_END): S.SPEAKING,            # ... and so is the turn that speech produces
    (S.SPEAKING, E.TTS_FINISHED): S.SPEAKING,        # all audio sent; the browser is still playing it
    (S.SPEAKING, E.PLAYBACK_ENDED): S.LISTENING,
    (S.SPEAKING, E.USER_BARGE_IN): S.INTERRUPTED,    # only when BARGE_IN_ENABLED (Phase 9)
    (S.SPEAKING, E.ERROR): S.LISTENING,
    (S.SPEAKING, E.DISCONNECT): S.CLOSED,

    (S.INTERRUPTED, E.SPEECH_START): S.INTERRUPTED,
    (S.INTERRUPTED, E.TTS_FINISHED): S.INTERRUPTED,  # stale news about the answer that was just cut off
    (S.INTERRUPTED, E.PLAYBACK_ENDED): S.LISTENING,  # the browser confirmed its queue is empty
    (S.INTERRUPTED, E.TURN_END): S.THINKING,
    (S.INTERRUPTED, E.ERROR): S.LISTENING,
    (S.INTERRUPTED, E.DISCONNECT): S.CLOSED,
}

# Transitions that exist in the table but are reachable only with BARGE_IN_ENABLED=true.
BARGE_IN_ONLY: frozenset[tuple[State, Event]] = frozenset({(S.SPEAKING, E.USER_BARGE_IN)})


@dataclass(frozen=True)
class Result:
    legal: bool
    changed: bool
    from_state: State
    to_state: State
    event: Event | str


@dataclass
class ConversationMachine:
    barge_in_enabled: bool = False
    clock: Callable[[], float] = time.monotonic  # seconds
    state: State = State.IDLE
    totals_ms: dict[str, float] = field(default_factory=dict)
    transitions: int = 0
    illegal: int = 0

    def __post_init__(self) -> None:
        self._entered = self.clock()
        self._speaking_spans: list[list[float | None]] = []  # [start_ms, end_ms|None] of SPEAKING
        self._interrupt_times: list[float] = []  # ms at which the machine entered INTERRUPTED

    # ---- queries ----
    def can(self, event: Event) -> bool:
        key = (self.state, event)
        return key in TRANSITIONS and (self.barge_in_enabled or key not in BARGE_IN_ONLY)

    def ms_in_state(self) -> float:
        return (self.clock() - self._entered) * 1000

    def was_speaking_at(self, t_ms: float) -> bool:
        """Was the agent in SPEAKING at `t_ms` (same clock as `clock`, in ms)? Used to drop turns that began
        while the agent was talking, without any extra "ignore" flag."""
        for start, end in self._speaking_spans:
            if start <= t_ms and (end is None or t_ms <= end):
                return True
        return False

    def interrupted_since(self, t_ms: float) -> bool:
        """Did the agent get interrupted at or after `t_ms`? A speech burst that began while the agent was
        speaking and then interrupted it is a real turn, not an echo."""
        return any(t >= t_ms for t in self._interrupt_times)

    def totals(self) -> dict[str, float]:
        """Time spent per state in ms, including the state we are in right now."""
        out = {k: round(v, 1) for k, v in self.totals_ms.items()}
        if self.state != State.CLOSED:
            out[self.state.value] = round(out.get(self.state.value, 0.0) + self.ms_in_state(), 1)
        return out

    # ---- the one mutating call ----
    def fire(self, event: Event, reason: str = "", **context) -> Result:
        """Apply `event`. Legal -> maybe move and log `state_transition`; illegal -> log and ignore."""
        key = (self.state, event)
        new = TRANSITIONS.get(key)
        if new is None or (key in BARGE_IN_ONLY and not self.barge_in_enabled):
            self.illegal += 1
            level = log.debug if self.state == State.CLOSED else log.warning
            level("illegal_transition", extra={
                "state": self.state.value, "trigger": event.value, "reason": reason,
                "barge_in_enabled": self.barge_in_enabled, "ms_in_state": round(self.ms_in_state(), 1), **context,
            })
            return Result(False, False, self.state, self.state, event)
        now = self.clock()
        in_prev_ms = (now - self._entered) * 1000
        old = self.state
        changed = new != old
        if changed:
            self.totals_ms[old.value] = self.totals_ms.get(old.value, 0.0) + in_prev_ms
            self._entered = now
            self.state = new
            if new == State.INTERRUPTED:
                self._interrupt_times = (self._interrupt_times + [now * 1000])[-20:]
            if new == State.SPEAKING:
                self._speaking_spans.append([now * 1000, None])
            elif old == State.SPEAKING and self._speaking_spans:
                self._speaking_spans[-1][1] = now * 1000
            self._speaking_spans = self._speaking_spans[-20:]  # only recent history matters
        self.transitions += 1
        log.info("state_transition", extra={
            "from": old.value, "to": new.value, "trigger": event.value, "reason": reason,
            "changed": changed, "ms_in_prev_state": round(in_prev_ms, 1), **context,
        })
        return Result(True, changed, old, new, event)
