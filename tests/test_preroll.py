from app.pipeline.preroll import PreRollBuffer

F = 640  # bytes per 20 ms frame


def frame(n: int) -> bytes:
    return bytes([n]) * F


def test_ring_keeps_only_last_300ms_of_frames():
    b = PreRollBuffer(preroll_ms=300)
    for i in range(40):
        b.push(frame(i))
    audio = b.on_speech_start()
    # 300 ms = 15 frames; ring holds the newest 15 (frames 25..39)
    assert audio == b"".join(frame(i) for i in range(25, 40))


def test_start_returns_preroll_plus_speech_so_far_then_end_returns_everything():
    b = PreRollBuffer(preroll_ms=100)  # 5 frames
    for i in range(20):
        b.push(frame(i))
    first = b.on_speech_start()
    assert first == b"".join(frame(i) for i in range(15, 20))
    assert b.collecting
    for i in range(20, 30):
        b.push(frame(i))
    assert b.on_speech_end() == b"".join(frame(i) for i in range(15, 30))
    assert not b.collecting


def test_after_end_it_goes_back_to_a_fresh_ring():
    b = PreRollBuffer(preroll_ms=100)
    b.push(frame(1))
    b.on_speech_start()
    b.on_speech_end()
    for i in range(10, 20):
        b.push(frame(i))
    assert b.on_speech_start() == b"".join(frame(i) for i in range(15, 20))


def test_short_history_returns_what_it_has():
    b = PreRollBuffer(preroll_ms=300)
    b.push(frame(1))
    b.push(frame(2))
    assert b.on_speech_start() == frame(1) + frame(2)


def test_end_without_start_is_empty():
    assert PreRollBuffer().on_speech_end() == b""


def test_utterance_is_capped_to_protect_memory():
    b = PreRollBuffer(preroll_ms=100, max_utterance_ms=200)  # 10 frames max
    b.on_speech_start()
    for i in range(50):
        b.push(frame(i))
    assert len(b.on_speech_end()) == 10 * F
    assert b.truncated
