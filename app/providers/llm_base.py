"""The interface every LLM provider implements, so providers can be swapped."""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import AsyncIterator


@dataclass
class LLMStats:
    """Filled in by the provider while it streams. The caller passes one in per turn."""
    ttft_ms: float | None = None  # request start -> first text delta
    total_ms: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    stop_reason: str | None = None
    attempts: int = 0
    fallback: bool = False  # the spoken fallback line was produced instead of a real answer
    cancelled: bool = False
    error: str | None = None  # exception class name of the last failure, if any
    request_id: str | None = None


class LLMProvider(ABC):
    @abstractmethod
    def stream(self, system: str, messages: list[dict], stats: LLMStats) -> AsyncIterator[str]:
        """Yield text deltas as they arrive. Cancelling the consuming task (or closing the
        generator) must stop the request immediately. On failure the provider yields a short
        spoken fallback line instead of raising, and sets stats.fallback."""
