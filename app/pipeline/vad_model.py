"""Silero VAD (v6.3 ONNX) on CPU via onnxruntime. No PyTorch.

Two classes with different lifetimes:
  SileroModel      one per PROCESS: the loaded network (read-only, safe to share).
  SileroVadStream  one per SESSION: the recurrent state + audio context. If this were
                   shared, user A's audio would leak into user B's speech probabilities.

Model I/O (verified against the official repo, tag v6.3):
  input  float32 [1, 64 + 512]  = last 64 samples of the previous chunk + 512 new samples
  state  float32 [2, 1, 128]    = LSTM state carried between chunks
  sr     int64 scalar (16000)
  -> output [1, 1] speech probability, stateN [2, 1, 128]
"""
import time
from typing import NamedTuple

import numpy as np
import onnxruntime as ort

from app.pipeline.reframer import Reframer
from app.utils.logging import get_logger

log = get_logger("vad")

SAMPLE_RATE = 16000
CHUNK_SAMPLES = 512  # 32 ms, the only size the 16 kHz model accepts
CONTEXT_SAMPLES = 64
CHUNK_MS = CHUNK_SAMPLES * 1000 / SAMPLE_RATE


class VadChunk(NamedTuple):
    prob: float
    t_ms: float  # END of this chunk on the stream's audio clock
    infer_ms: float


class SileroModel:
    def __init__(self, path: str) -> None:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1  # tiny model: more threads only add overhead
        opts.inter_op_num_threads = 1
        self._session = ort.InferenceSession(path, sess_options=opts, providers=["CPUExecutionProvider"])
        self._sr = np.array(SAMPLE_RATE, dtype=np.int64)
        self.warmup()

    def infer(self, x: np.ndarray, state: np.ndarray) -> tuple[float, np.ndarray]:
        out, new_state = self._session.run(None, {"input": x, "state": state, "sr": self._sr})
        return float(out[0, 0]), new_state

    def warmup(self) -> None:
        """First run is slower (allocations); pay that cost at startup, not on a user's call."""
        x = np.zeros((1, CONTEXT_SAMPLES + CHUNK_SAMPLES), dtype=np.float32)
        for _ in range(3):
            self.infer(x, np.zeros((2, 1, 128), dtype=np.float32))


class SileroVadStream:
    def __init__(self, model: SileroModel, slow_ms: float = 10.0) -> None:
        self._model = model
        self._slow_ms = slow_ms
        self._reframer = Reframer(CHUNK_SAMPLES * 2)
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros(CONTEXT_SAMPLES, dtype=np.float32)
        self.chunks = 0
        self.infer_total_ms = 0.0
        self.infer_max_ms = 0.0

    def push(self, pcm16: bytes) -> list[VadChunk]:
        """Feed raw 16 kHz mono PCM16 bytes (any length). Returns one result per full chunk."""
        results = []
        for chunk in self._reframer.push(pcm16):
            samples = np.frombuffer(chunk, dtype="<i2").astype(np.float32) / 32768.0
            x = np.concatenate((self._context, samples))[np.newaxis, :]

            t0 = time.perf_counter()
            prob, self._state = self._model.infer(x, self._state)
            infer_ms = (time.perf_counter() - t0) * 1000

            self._context = x[0, -CONTEXT_SAMPLES:].copy()
            self.chunks += 1
            self.infer_total_ms += infer_ms
            self.infer_max_ms = max(self.infer_max_ms, infer_ms)
            if infer_ms > self._slow_ms:
                log.warning("vad_slow_inference", extra={"infer_ms": round(infer_ms, 2), "limit_ms": self._slow_ms})
            results.append(VadChunk(prob, self.chunks * CHUNK_MS, infer_ms))
        return results
