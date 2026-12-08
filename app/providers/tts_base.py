"""The interface every text-to-speech provider implements, so providers can be swapped
(Smallest AI today; Cartesia or Sarvam Bulbul later).

Life of one answer:   speak(chunk) ... speak(chunk)  ->  end_of_answer()  ->  events: audio..., done
Cancel (user spoke / disconnect):  cancel()  ->  no more audio from the cancelled answer, ever.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import AsyncIterator, Literal


@dataclass(frozen=True)
class TTSEvent:
    kind: Literal["audio", "done", "error", "closed"]
    audio: bytes = b""  # audio: raw PCM16 little-endian mono at `sample_rate`
    message: str = ""  # error description
    fatal: bool = False  # error only: the provider gave up (no more audio until the session ends)


class TTSProvider(ABC):
    sample_rate: int  # Hz of the PCM16 this provider produces (told to the browser)

    @abstractmethod
    async def start(self) -> None:
        """Begin connecting (pre-connect). Returns quickly; text sent before it is ready is held."""

    @abstractmethod
    async def speak(self, text: str) -> None:
        """Queue one text chunk of the current answer, in order. Starts synthesis as early as possible."""

    @abstractmethod
    async def end_of_answer(self) -> None:
        """No more text for this answer. The provider emits `done` once all its audio was delivered."""

    @abstractmethod
    async def cancel(self) -> None:
        """Drop the current answer NOW: stop sending text, abort generation, discard audio not yet
        delivered. The provider is immediately ready for the next answer."""

    @abstractmethod
    def events(self) -> AsyncIterator[TTSEvent]:
        """Async stream of events. Ends after the `closed` event."""

    @abstractmethod
    async def close(self) -> None:
        """Stop everything and close the connection. Safe to call twice."""
