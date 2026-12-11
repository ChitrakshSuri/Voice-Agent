"""The voice assistant's LLM stage, backed by the shared AgentRuntime. It is an `LLMProvider`, so Session, the sentence
chunker, the TTS stage, barge-in and generation ids are untouched: Session still iterates text deltas.
Only spoken text is yielded; tool requests are executed by the runtime and never reach the chunker or the TTS.
Cancellation: the Session cancels the task iterating this generator; the CancelledError surfaces at whichever await the
runtime is in (model stream, tool call, tool wait), the Anthropic stream and the tool call are cleaned up by their context
managers, and nothing is yielded afterwards."""
import asyncio
from typing import AsyncIterator

from app.agent.runtime import AgentBusy, AgentResult, AgentRuntime, AgentUnavailable, ModelMode, RunContext
from app.providers.llm_base import LLMProvider, LLMStats
from app.utils.logging import get_logger

log = get_logger("agent.voice")


class AgentVoiceLLM(LLMProvider):
    """One per session (it carries the session id and the current generation for events)."""

    def __init__(self, runtime: AgentRuntime, *, session_id: str, mode: ModelMode, emit=None, fallback_text: str = "", turn_gate=None) -> None:
        self.runtime, self.session_id, self.mode, self.emit = runtime, session_id, mode, emit
        self.turn_gate = turn_gate  # (mode_value) -> Decision-like: a per-client quota / global budget check made before every answer
        self.fallback_text = fallback_text
        self._turn_id: int | None = None
        self._generation_id: int | None = None
        self.last: AgentResult | None = None

    def bind(self, generation_id: int, turn_id: int | None) -> None:
        """Called by Session just before each answer: the ids every event of this answer carries."""
        self._generation_id, self._turn_id = generation_id, turn_id

    async def stream(self, system: str, messages: list[dict], stats: LLMStats) -> AsyncIterator[str]:
        if self.turn_gate is not None:
            decision = self.turn_gate(self.mode.value)
            if not decision.allowed:  # said aloud, never silence; nothing is sent to the model
                stats.error, stats.fallback = "quota", True
                yield decision.message or "I have reached my usage limit for now."
                return
        ctx = RunContext(self.session_id, self._turn_id, self._generation_id, self.emit)
        res = AgentResult("", "", self.mode.value)
        self.last = res
        produced = False
        try:
            async for delta in self.runtime.stream(messages, res, mode=self.mode, channel="voice", base_system=system or None, ctx=ctx):
                produced = True
                yield delta
        except (asyncio.CancelledError, GeneratorExit):
            stats.cancelled = True
            raise
        except (AgentUnavailable, AgentBusy) as e:
            stats.error = type(e).__name__
            if not produced:  # never go silent: a short spoken line instead
                stats.fallback = True
                yield self.fallback_text or "Sorry, I had trouble with that. Could you say it again?"
        finally:
            stats.ttft_ms = res.first_token_ms
            stats.total_ms = res.total_ms
            stats.input_tokens, stats.output_tokens = res.input_tokens or None, res.output_tokens or None
            stats.attempts = max(res.iterations, 1)
            log.info("agent_voice_turn", extra={"mode": res.mode, "model": res.model, "iterations": res.iterations,
                                                  "tools": [t["name"] for t in res.tool_calls], "outcome": res.outcome})
