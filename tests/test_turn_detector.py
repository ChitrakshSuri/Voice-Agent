"""TurnDetector tests use fake events with explicit timestamps: no network, no clock."""
from app.pipeline.turn_detector import EmptyTurn, LateTranscript, TurnDetector, TurnEnd


def end(events):
    assert len(events) == 1 and isinstance(events[0], TurnEnd), events
    return events[0]


def test_normal_turn_ends_when_vad_end_and_final_both_arrive():
    t = TurnDetector()
    t.on_speech_start(0)
    t.on_interim("hello", 400)
    assert t.on_final("hello there", 900, speech_final=False) == []  # a final alone is not enough
    assert t.on_speech_end(1500) == []  # VAD end alone is not enough either
    e = end(t.on_final("how are you", 1700, from_finalize=True))  # the flush answer
    assert e.text == "hello there how are you"
    assert e.reason == "final"
    assert e.speech_end_to_final_ms == 200  # 1700 - 1500
    assert e.turn_index == 1 and t.turn_count == 1


def test_final_that_already_arrived_before_vad_end_finishes_immediately():
    t = TurnDetector()
    t.on_speech_start(0)
    t.on_final("what time is it", 800, speech_final=True)  # STT's own endpointing already fired
    e = end(t.on_speech_end(1300))
    assert e.text == "what time is it" and e.speech_end_to_final_ms == 0


def test_slow_stt_waits_then_finishes_when_final_arrives():
    t = TurnDetector(stt_timeout_ms=1500)
    t.on_speech_start(0)
    t.on_interim("book a", 500)
    t.on_speech_end(1000)
    assert t.deadline_ms == 2500
    assert t.tick(2000) == []  # still waiting, inside the timeout
    e = end(t.on_final("book a table", 2300, from_finalize=True))
    assert e.reason == "final" and e.speech_end_to_final_ms == 1300


def test_timeout_fallback_uses_what_we_have_including_interim():
    t = TurnDetector(stt_timeout_ms=1500)
    t.on_speech_start(0)
    t.on_final("turn on", 600)
    t.on_interim("the lights", 900)
    t.on_speech_end(1000)
    assert t.tick(2499) == []
    e = end(t.tick(2500))
    assert e.reason == "timeout"
    assert e.text == "turn on the lights"
    assert e.speech_end_to_final_ms == 1500
    assert t.deadline_ms is None  # nothing pending afterwards


def test_user_continues_speaking_merges_into_same_turn():
    t = TurnDetector()
    t.on_speech_start(0)
    t.on_final("I want to", 700)
    t.on_speech_end(1200)  # not settled yet
    assert t.on_speech_start(1500) == []  # user resumes: the turn is still open
    assert t.deadline_ms is None  # no timeout while the user is speaking
    t.on_final("book a flight", 2200)
    t.on_speech_end(2600)
    e = end(t.on_final("", 2800, from_finalize=True))
    assert e.text == "I want to book a flight"  # one merged turn
    assert t.turn_count == 1


def test_stale_settled_flag_is_cleared_when_speech_resumes():
    t = TurnDetector()
    t.on_speech_start(0)
    t.on_final("first part", 600, speech_final=True)  # settled...
    t.on_speech_start(900)  # ...but the user keeps going
    assert t.on_speech_end(1500) == []  # must wait for NEW words, not end instantly
    e = end(t.on_final("second part", 1700, from_finalize=True))
    assert e.text == "first part second part"


def test_empty_transcripts_are_ignored():
    t = TurnDetector()
    t.on_speech_start(0)
    t.on_interim("   ", 300)
    t.on_final("", 500)
    t.on_speech_end(1000)
    assert t.on_final("", 1100, from_finalize=True) == [EmptyTurn()]  # noise: no words, no turn
    assert t.turn_count == 0
    assert t.deadline_ms is None


def test_empty_turn_that_times_out_produces_nothing():
    t = TurnDetector(stt_timeout_ms=1500)
    t.on_speech_start(0)
    t.on_speech_end(600)
    assert t.tick(2100) == [EmptyTurn()]
    assert t.turn_count == 0


def test_utterance_end_event_settles_the_turn():
    t = TurnDetector()
    t.on_speech_start(0)
    t.on_final("good morning", 700)
    t.on_speech_end(1200)
    e = end(t.on_utterance_end(1900))
    assert e.text == "good morning"


def test_words_after_the_turn_ended_are_reported_as_late():
    t = TurnDetector(stt_timeout_ms=500)
    t.on_speech_start(0)
    t.on_speech_end(300)
    assert t.tick(900) == [EmptyTurn()]  # timed out empty
    assert t.on_final("too late", 1000) == [LateTranscript("too late")]


def test_turns_are_numbered():
    t = TurnDetector()
    for i, text in enumerate(["one", "two"], start=1):
        t.on_speech_start(i * 10_000)
        t.on_final(text, i * 10_000 + 500, speech_final=True)
        assert end(t.on_speech_end(i * 10_000 + 1000)).turn_index == i
