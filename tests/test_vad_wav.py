"""Integration tests with a real recording: real model + real speech, 20 ms frames like the browser.

Fixture: tests/fixtures/speech_test.wav (16 kHz, mono, 16-bit).
Ground truth (what YOU recorded) lives in tests/fixtures/speech_test.expected.json:
    {"tolerance_ms": 300, "segments": [[1.1, 2.3], [3.5, 5.2], ...]}     # [start_s, end_s]
Run with `pytest -s tests/test_vad_wav.py` to see the detected segments printed.
"""
import json
import wave

import pytest

from app.pipeline.preroll import PreRollBuffer
from app.pipeline.vad_model import SileroVadStream
from app.pipeline.vad_state import VadStateMachine
from tests.conftest import ROOT

WAV = ROOT / "tests" / "fixtures" / "speech_test.wav"
EXPECTED = ROOT / "tests" / "fixtures" / "speech_test.expected.json"


@pytest.fixture(scope="module")
def detected(silero_model):
    """Stream the WAV through re-framer -> model -> state machine -> pre-roll."""
    if not WAV.exists():
        pytest.skip(f"Missing {WAV}: record a 16 kHz mono WAV (silence, speech, silence, speech...).")
    with wave.open(str(WAV), "rb") as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (16000, 1, 2), \
            "fixture must be 16 kHz, mono, 16-bit"
        pcm = w.readframes(w.getnframes())

    stream, sm, preroll = SileroVadStream(silero_model), VadStateMachine(), PreRollBuffer()
    events, utterances = [], []
    for i in range(0, len(pcm) - 639, 640):  # 20 ms frames
        frame = pcm[i : i + 640]
        preroll.push(frame)
        for chunk in stream.push(frame):
            for ev in sm.update(chunk.prob, chunk.t_ms):
                events.append(ev)
                if ev.kind == "speech_start":
                    preroll.on_speech_start()
                elif ev.kind == "speech_end":
                    utterances.append(preroll.on_speech_end())

    starts = [e for e in events if e.kind == "speech_start"]
    ends = [e for e in events if e.kind == "speech_end"]
    segments = [(s.t_ms / 1000, e.t_ms / 1000) for s, e in zip(starts, ends)]
    print(f"\n{'#':>3} {'start s':>8} {'end s':>8} {'dur s':>7}")
    for n, (a, b) in enumerate(segments, 1):
        print(f"{n:>3} {a:8.2f} {b:8.2f} {b - a:7.2f}")
    return {"events": events, "segments": segments, "utterances": utterances, "still_open": sm.in_speech}


def test_events_are_well_formed(detected):
    seq = [e.kind for e in detected["events"] if e.kind != "barge_in"]
    assert seq and seq == ["speech_start", "speech_end"] * (len(seq) // 2), seq  # strictly alternating
    assert not detected["still_open"], "recording ends mid-speech: add trailing silence (> 0.6 s)"
    assert all(len(u) > 0 for u in detected["utterances"])
    assert all(b - a > 0.15 for a, b in detected["segments"])  # nothing shorter than min_speech


def test_segments_match_what_was_recorded(detected):
    if not EXPECTED.exists():
        pytest.skip(f"Missing {EXPECTED}: list the [start_s, end_s] of each utterance you recorded.")
    spec = json.loads(EXPECTED.read_text())
    tol = spec.get("tolerance_ms", 300) / 1000
    want, got = spec["segments"], detected["segments"]
    assert len(got) == len(want), f"expected {len(want)} utterances, detected {len(got)}: {got}"
    for n, ((ws, we), (gs, ge)) in enumerate(zip(want, got), 1):
        assert abs(gs - ws) <= tol, f"utterance {n}: start {gs:.2f}s vs expected {ws}s"
        assert abs(ge - we) <= tol, f"utterance {n}: end {ge:.2f}s vs expected {we}s"
