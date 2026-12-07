"""State machine tests use fake probability lists: no model, no audio."""
import pytest

from app.pipeline.vad_state import VadConfig, VadStateMachine

CH = 32  # ms per chunk
HI, LO = 0.9, 0.05


def run(probs, cfg=None):
    sm = VadStateMachine(cfg)
    events = []
    for i, p in enumerate(probs):
        events += sm.update(p, (i + 1) * CH)  # t = END of chunk i
    return events


def kinds(events):
    return [e.kind for e in events]


def test_silence_makes_no_events():
    assert run([LO] * 100) == []


def test_short_blip_is_ignored():
    # 3 chunks = 96 ms: below min_speech (150) and barge_in (200)
    assert run([LO] * 5 + [HI] * 3 + [LO] * 40) == []


def test_normal_speech_sequence_and_timestamps():
    ev = run([LO] * 10 + [HI] * 40 + [LO] * 30)
    assert kinds(ev) == ["speech_start", "barge_in", "speech_end"]
    start, barge, end = ev
    assert start.t_ms == 10 * CH  # onset is backdated to when speech began
    assert start.detected_ms == 15 * CH  # confirmed after 5 chunks = 160 ms >= 150
    assert barge.detected_ms == 17 * CH  # 7 chunks = 224 ms >= 200
    assert end.t_ms == 50 * CH  # speech stopped here...
    assert end.detected_ms == 50 * CH + 16 * CH  # ...confirmed after 512 ms >= 500 of silence
    assert end.duration_ms == 40 * CH


def test_pause_shorter_than_min_silence_does_not_split_the_turn():
    # 10 low chunks = 320 ms < 500 ms
    ev = run([HI] * 20 + [LO] * 10 + [HI] * 20 + [LO] * 30)
    assert kinds(ev).count("speech_start") == 1
    assert kinds(ev).count("speech_end") == 1
    assert ev[-1].duration_ms == (20 + 10 + 20) * CH  # one turn spanning the pause


def test_long_pause_splits_into_two_turns():
    ev = run([HI] * 20 + [LO] * 20 + [HI] * 20 + [LO] * 20)
    assert [k for k in kinds(ev) if k != "barge_in"] == ["speech_start", "speech_end"] * 2


def test_hysteresis_keeps_speech_between_thresholds():
    # 0.4 is under activation (0.5) but over deactivation (0.35): stays speaking
    ev = run([HI] * 6 + [0.4] * 60)
    assert "speech_end" not in kinds(ev)


def test_hysteresis_does_not_start_speech_between_thresholds():
    assert run([0.4] * 60) == []


def test_dip_below_deactivation_ends_streak_and_needs_activation_again():
    # after a dip to 0.1, 0.4 is no longer enough to restart a streak
    ev = run([HI] * 6 + [0.1] * 2 + [0.4] * 60 + [LO] * 30)
    assert kinds(ev).count("speech_end") == 1
    assert ev[-1].t_ms == 6 * CH  # the 0.4s never counted as speech


def test_barge_in_can_fire_before_speech_start_with_its_own_setting():
    cfg = VadConfig(min_speech_ms=300, barge_in_min_speech_ms=100)
    ev = run([HI] * 20, cfg)
    assert kinds(ev) == ["barge_in", "speech_start"]
    assert ev[0].detected_ms < ev[1].detected_ms


def test_custom_min_silence():
    ev = run([HI] * 20 + [LO] * 40, VadConfig(min_silence_ms=200))
    assert ev[-1].kind == "speech_end"
    assert ev[-1].detected_ms - ev[-1].t_ms < 250


def test_in_speech_property_and_reset():
    sm = VadStateMachine()
    for i in range(10):
        sm.update(HI, (i + 1) * CH)
    assert sm.in_speech
    sm.reset()
    assert not sm.in_speech


def test_config_validation():
    with pytest.raises(ValueError):
        VadConfig(activation_threshold=0.3, deactivation_threshold=0.5)
    with pytest.raises(ValueError):
        VadConfig(min_silence_ms=-1)
