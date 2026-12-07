from app.pipeline.audio_gate import AudioGate


def test_closed_until_speech_then_open_through_tail():
    g = AudioGate(tail_ms=200)
    assert not g.is_open(0)
    assert g.on_speech_start(1000) is True  # closed -> caller must flush the pre-roll
    assert g.is_open(1500)
    g.on_speech_end(2000)
    assert g.is_open(2100)  # inside the tail
    assert g.is_open(2199)
    assert not g.is_open(2200)  # tail over
    assert not g.is_open(5000)


def test_speech_restarting_during_tail_keeps_gate_open_without_second_preroll():
    g = AudioGate(tail_ms=200)
    g.on_speech_start(0)
    g.on_speech_end(1000)
    assert g.on_speech_start(1100) is False  # audio is already flowing
    assert g.is_open(5000)  # tail was cancelled


def test_speech_after_gate_closed_flushes_preroll_again():
    g = AudioGate(tail_ms=100)
    g.on_speech_start(0)
    g.on_speech_end(500)
    assert not g.is_open(700)
    assert g.on_speech_start(3000) is True


def test_gating_disabled_streams_everything_and_never_flushes_preroll():
    g = AudioGate(enabled=False)
    assert g.is_open(0)
    assert g.on_speech_start(100) is False
    g.on_speech_end(200)
    assert g.is_open(10_000)
