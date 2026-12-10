"""The state machine on its own: every legal transition, every illegal one, logging, barge-in gating, timing."""
import itertools
import logging

import pytest

from app.pipeline.conversation_state import BARGE_IN_ONLY, TRANSITIONS, ConversationMachine, Event, State


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t

    def advance(self, ms):
        self.t += ms / 1000


def machine_in(state, barge_in=False, clock=None):
    m = ConversationMachine(barge_in_enabled=barge_in, clock=clock or Clock())
    m.state = state
    return m


LEGAL = [(s, e, to) for (s, e), to in TRANSITIONS.items() if (s, e) not in BARGE_IN_ONLY]
ILLEGAL = [(s, e) for s, e in itertools.product(State, Event) if (s, e) not in TRANSITIONS]


@pytest.mark.parametrize("state,event,expected", LEGAL, ids=[f"{s.value}+{e.value}" for s, e, _ in LEGAL])
def test_every_legal_transition(state, event, expected):
    m = machine_in(state)
    r = m.fire(event, "test")
    assert (r.legal, m.state, r.changed) == (True, expected, expected != state)


@pytest.mark.parametrize("state,event", ILLEGAL, ids=[f"{s.value}+{e.value}" for s, e in ILLEGAL])
def test_every_illegal_transition_is_ignored_not_raised(state, event):
    m = machine_in(state)
    r = m.fire(event, "test")
    assert (r.legal, r.changed, m.state) == (False, False, state)
    assert m.illegal == 1


def test_closed_is_terminal():
    m = machine_in(State.CLOSED)
    assert not any(m.fire(e).legal for e in Event)


def test_interrupted_is_unreachable_without_barge_in_enabled():
    m = machine_in(State.SPEAKING, barge_in=False)
    assert not m.can(Event.USER_BARGE_IN)
    assert m.fire(Event.USER_BARGE_IN, "user spoke").legal is False and m.state == State.SPEAKING
    seen, todo = {State.IDLE}, [State.IDLE]  # everything reachable from the start without the barge-in entry
    while todo:
        cur = todo.pop()
        for (s, e), to in TRANSITIONS.items():
            if s == cur and (s, e) not in BARGE_IN_ONLY and to not in seen:
                seen.add(to); todo.append(to)
    assert State.INTERRUPTED not in seen and State.SPEAKING in seen


def test_interrupted_is_reachable_with_barge_in_enabled_and_leaves_again():
    m = machine_in(State.SPEAKING, barge_in=True)
    assert m.can(Event.USER_BARGE_IN)
    assert m.fire(Event.USER_BARGE_IN).to_state == State.INTERRUPTED
    assert m.fire(Event.PLAYBACK_ENDED).to_state == State.LISTENING


def test_one_full_turn_walks_the_expected_path():
    m = ConversationMachine(clock=Clock())
    path = [m.fire(e).to_state for e in (
        Event.START, Event.SPEECH_START, Event.TURN_END, Event.FIRST_AUDIO_READY, Event.TTS_FINISHED,
        Event.PLAYBACK_ENDED, Event.DISCONNECT)]
    assert path == [State.LISTENING, State.LISTENING, State.THINKING, State.SPEAKING, State.SPEAKING,
                    State.LISTENING, State.CLOSED]


def test_state_transition_log_line_has_from_to_trigger_reason_and_time_in_previous_state(caplog):
    clock = Clock()
    m = ConversationMachine(clock=clock)
    m.fire(Event.START, "boot")
    clock.advance(250)
    with caplog.at_level(logging.INFO, logger="conversation_state"):
        m.fire(Event.TURN_END, "answer_started")
    (rec,) = [r for r in caplog.records if r.getMessage() == "state_transition" and r.trigger == "turn_end"]
    assert getattr(rec, "from") == "listening" and rec.to == "thinking"
    assert rec.trigger == "turn_end" and rec.reason == "answer_started" and rec.changed is True
    assert rec.ms_in_prev_state == pytest.approx(250, abs=1)


def test_illegal_transition_is_logged_with_full_context(caplog):
    m = machine_in(State.LISTENING)
    with caplog.at_level(logging.WARNING, logger="conversation_state"):
        m.fire(Event.PLAYBACK_ENDED, "stale", stage="tts")
    (rec,) = [r for r in caplog.records if r.getMessage() == "illegal_transition"]
    assert (rec.state, rec.trigger, rec.reason, rec.stage) == ("listening", "playback_ended", "stale", "tts")
    assert rec.levelno == logging.WARNING


def test_time_per_state_totals_include_the_current_state():
    clock = Clock()
    m = ConversationMachine(clock=clock)
    m.fire(Event.START)
    clock.advance(1000); m.fire(Event.TURN_END)
    clock.advance(400); m.fire(Event.FIRST_AUDIO_READY)
    clock.advance(2000)
    t = m.totals()
    assert t["listening"] == pytest.approx(1000, abs=1) and t["thinking"] == pytest.approx(400, abs=1)
    assert t["speaking"] == pytest.approx(2000, abs=1)
    m.fire(Event.DISCONNECT)
    assert m.totals()["speaking"] == pytest.approx(2000, abs=1)  # closed: nothing keeps counting


def test_was_speaking_at_knows_past_and_current_speaking_spans():
    clock = Clock()
    m = ConversationMachine(clock=clock)
    m.fire(Event.START); m.fire(Event.TURN_END)
    clock.advance(100); m.fire(Event.FIRST_AUDIO_READY)
    start = clock() * 1000
    clock.advance(500)
    assert m.was_speaking_at(start + 100)  # still speaking
    m.fire(Event.PLAYBACK_ENDED)
    clock.advance(300)
    assert m.was_speaking_at(start + 100) and m.was_speaking_at(start + 500)  # remembered after it ended
    assert not m.was_speaking_at(start - 50) and not m.was_speaking_at(start + 600)


def test_interrupted_since_remembers_when_the_agent_was_interrupted():
    clock = Clock()
    m = ConversationMachine(barge_in_enabled=True, clock=clock)
    m.fire(Event.START); m.fire(Event.TURN_END); m.fire(Event.FIRST_AUDIO_READY)
    burst_start = clock() * 1000
    clock.advance(300)
    assert not m.interrupted_since(burst_start)
    m.fire(Event.USER_BARGE_IN)
    m.fire(Event.PLAYBACK_ENDED)
    assert m.interrupted_since(burst_start) and not m.interrupted_since(clock() * 1000 + 1)
