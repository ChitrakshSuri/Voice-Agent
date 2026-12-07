"""The interface every speech-to-text provider implements, so providers can be swapped."""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import AsyncIterator, Literal


@dataclass(frozen=True)
class STTEvent:
    kind: Literal["interim", "final", "utterance_end", "error", "closed"]
    text: str = ""
    speech_final: bool = False  # provider's own "this utterance is complete" hint (finals only)
    from_finalize: bool = False  # this final answers our finalize() call
    confidence: float = 0.0
    start_s: float = 0.0
    duration_s: float = 0.0
    message: str = ""  # error description
    fatal: bool = False  # error only: the provider gave up (no more events except `closed`)


class STTProvider(ABC):
    @abstractmethod
    async def start(self) -> None:
        """Begin connecting (pre-connect). Returns quickly; audio sent before it is ready is buffered."""

    @abstractmethod
    async def send_audio(self, pcm16: bytes) -> None:
        """Send 16 kHz mono PCM16. Never loses audio while (re)connecting (bounded buffer)."""

    @abstractmethod
    def events(self) -> AsyncIterator[STTEvent]:
        """Async stream of events. Ends after the `closed` event."""

    @abstractmethod
    async def finalize(self) -> None:
        """Ask the provider to flush: turn pending audio into final transcripts now."""

    @abstractmethod
    async def close(self) -> None:
        """Flush, close the connection and stop all tasks. Safe to call twice."""
