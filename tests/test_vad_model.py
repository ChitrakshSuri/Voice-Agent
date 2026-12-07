"""Needs the real ONNX model (present in the Docker image); skipped otherwise."""
import numpy as np

from app.pipeline.vad_model import SileroVadStream

FRAME_BYTES = 640  # 20 ms
silence = bytes(FRAME_BYTES)


def noise(seed: int) -> bytes:
    rng = np.random.default_rng(seed)
    return (rng.standard_normal(320) * 3000).astype("<i2").tobytes()


def test_silence_has_low_probability(silero_model):
    stream = SileroVadStream(silero_model)
    probs = [c.prob for _ in range(50) for c in stream.push(silence)]
    assert probs and max(probs) < 0.1


def test_20ms_frames_give_32ms_chunks_with_timestamps(silero_model):
    stream = SileroVadStream(silero_model)
    chunks = [c for _ in range(25) for c in stream.push(silence)]  # 500 ms -> 15 chunks
    assert len(chunks) == 15
    assert [c.t_ms for c in chunks[:3]] == [32.0, 64.0, 96.0]
    assert all(0.0 <= c.prob <= 1.0 and c.infer_ms >= 0 for c in chunks)


def test_state_is_per_stream_not_shared(silero_model):
    a, b, fresh = (SileroVadStream(silero_model) for _ in range(3))
    for i in range(60):  # stream A hears noise; B and `fresh` hear silence
        a.push(noise(i))
    pb = [c.prob for _ in range(60) for c in b.push(silence)]
    pf = [c.prob for _ in range(60) for c in fresh.push(silence)]
    assert pb == pf  # A's audio did not leak into B
