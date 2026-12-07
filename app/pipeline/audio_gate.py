"""Decides when audio is sent to the (paid) STT provider. Pure logic on the audio clock.

Gate OPEN  from speech_start until `tail_ms` after speech_end.
Gate CLOSED otherwise: the provider connection stays up with KeepAlive but no audio is billed.
If speech restarts during the tail the gate simply stays open (no second pre-roll flush).
With gating disabled the gate is always open (continuous streaming).
"""


class AudioGate:
    def __init__(self, tail_ms: float = 200, enabled: bool = True) -> None:
        self.tail_ms = tail_ms
        self.enabled = enabled
        self._open = False
        self._close_at: float | None = None

    def is_open(self, now_ms: float) -> bool:
        if not self.enabled:
            return True
        if self._open and self._close_at is not None and now_ms >= self._close_at:
            self._open = False
            self._close_at = None
        return self._open

    def on_speech_start(self, now_ms: float) -> bool:
        """Returns True if the caller must now flush the pre-roll to the provider
        (the gate was closed); False if audio is already flowing."""
        was_open = self.is_open(now_ms)
        self._open = True
        self._close_at = None
        return self.enabled and not was_open

    def on_speech_end(self, now_ms: float) -> None:
        if self._open:
            self._close_at = now_ms + self.tail_ms
