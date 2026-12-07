"""Re-frame an arbitrary byte stream into fixed-size chunks. Pure logic, no I/O.

The browser sends 20 ms frames (640 bytes) but Silero needs exactly 512 samples
(32 ms = 1024 bytes). 20 ms and 32 ms don't divide evenly, so we accumulate bytes and
emit a chunk each time 1024 are available, keeping the remainder for next time.
"""


class Reframer:
    def __init__(self, chunk_bytes: int) -> None:
        if chunk_bytes <= 0:
            raise ValueError("chunk_bytes must be positive")
        self.chunk_bytes = chunk_bytes
        self._buf = bytearray()

    def push(self, data: bytes) -> list[bytes]:
        """Add bytes; return every complete chunk now available (possibly none)."""
        self._buf += data
        chunks = []
        while len(self._buf) >= self.chunk_bytes:
            chunks.append(bytes(self._buf[: self.chunk_bytes]))
            del self._buf[: self.chunk_bytes]
        return chunks

    @property
    def pending_bytes(self) -> int:
        return len(self._buf)

    def reset(self) -> None:
        self._buf.clear()
