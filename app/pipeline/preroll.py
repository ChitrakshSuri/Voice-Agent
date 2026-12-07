"""Pre-roll buffer: keeps recent audio so the start of a sentence isn't clipped.

VAD only confirms speech ~150-200 ms AFTER it began. By then the first word is already
in the past. So we always remember the last ~300 ms; when speech_start fires, that memory
(pre-roll + the speech so far) becomes the beginning of the utterance.

Usage (per session, call push() for EVERY incoming frame, before running the VAD on it):
    buf.push(frame)
    on speech_start: audio_so_far = buf.on_speech_start()
    on speech_end:   utterance    = buf.on_speech_end()
"""
from collections import deque

BYTES_PER_MS = 32  # 16 kHz * 2 bytes (PCM16 mono) / 1000


class PreRollBuffer:
    def __init__(self, preroll_ms: float = 300, max_utterance_ms: float = 60_000) -> None:
        self._preroll_bytes = int(preroll_ms * BYTES_PER_MS)
        self._max_bytes = int(max_utterance_ms * BYTES_PER_MS)  # memory safety cap
        self._ring: deque[bytes] = deque()
        self._ring_bytes = 0
        self._utterance: list[bytes] | None = None  # None = idle, list = collecting
        self._utterance_bytes = 0
        self.truncated = False

    @property
    def collecting(self) -> bool:
        return self._utterance is not None

    def push(self, frame: bytes) -> None:
        if self._utterance is None:
            self._ring.append(frame)
            self._ring_bytes += len(frame)
            # Drop the oldest frame while we'd still have >= preroll_bytes without it.
            while self._ring_bytes - len(self._ring[0]) >= self._preroll_bytes:
                self._ring_bytes -= len(self._ring.popleft())
        elif self._utterance_bytes + len(frame) <= self._max_bytes:
            self._utterance.append(frame)
            self._utterance_bytes += len(frame)
        else:
            self.truncated = True

    def on_speech_start(self) -> bytes:
        """Switch to collecting. Returns pre-roll + speech frames seen so far."""
        self._utterance = list(self._ring)
        self._utterance_bytes = self._ring_bytes
        self._ring.clear()
        self._ring_bytes = 0
        self.truncated = False
        return b"".join(self._utterance)

    def on_speech_end(self) -> bytes:
        """Return the full utterance (incl. trailing silence) and go back to idle."""
        if self._utterance is None:
            return b""
        audio = b"".join(self._utterance)
        self._utterance = None
        self._utterance_bytes = 0
        return audio
