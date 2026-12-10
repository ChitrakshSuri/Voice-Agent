"""Claude (Anthropic Messages API, streaming) as the LLM stage.

Docs used (platform.claude.com, read 2026-12-08): Models overview (Claude Haiku 5.5 is rated
"Fastest" and meant for latency-sensitive work), Streaming Messages, and the Haiku 5.5 notes on
thinking and sampling parameters. SDK: `anthropic` 2.18.0 (AsyncAnthropic + messages.stream).

Choices for voice:
  * model claude-haiku-5-5: fastest current model.
  * thinking disabled (Haiku 5.5 thinks by default, which delays the first word) and
    effort "low". `disabled` is accepted at effort high or lower on Haiku 5.5.
  * NO temperature/top_p/top_k: Haiku 5.5 rejects non-default sampling parameters (HTTP 400).
  * SDK retries off (max_retries=0): we run our own policy so we can guarantee "never retry
    after the first token" (a retry then would make the user hear the answer twice).
"""
import asyncio
import contextlib
import random
import time
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Literal

import anthropic
from pydantic import SecretStr

from app.config import Settings
from app.providers.llm_base import LLMProvider, LLMStats
from app.observability import get_hub
from app.utils.logging import get_logger

log = get_logger("llm.claude")

SLOW_FIRST_TOKEN_MS = 2500  # measured normal: 0.7-1.4 s

# Failures worth retrying (before the first token): rate limit, overload / 5xx, connection problems.
RETRYABLE = (anthropic.RateLimitError, anthropic.InternalServerError, anthropic.APIConnectionError)

DEFAULT_FALLBACK = "Sorry, I had trouble with that. Could you say it again?"


@dataclass
class ClaudeConfig:
    api_key: SecretStr = field(repr=False)  # repr=False: never printed, even by accident
    model: str = "claude-haiku-5-5"
    max_tokens: int = 300
    first_token_timeout_s: float = 8.0
    max_retries: int = 2  # retries AFTER the first attempt: at most 3 attempts in total
    retry_base_s: float = 0.5
    retry_max_s: float = 4.0
    effort: str | None = "low"  # output_config.effort; None = omit
    thinking: Literal["disabled", "adaptive", "omit"] = "disabled"
    fallback_text: str = DEFAULT_FALLBACK

    @classmethod
    def from_settings(cls, s: Settings) -> "ClaudeConfig":
        return cls(
            api_key=s.anthropic_api_key,
            model=s.llm_model,
            max_tokens=s.llm_max_tokens,
            first_token_timeout_s=s.llm_first_token_timeout_s,
            max_retries=s.llm_max_retries,
            effort=s.llm_effort or None,
            thinking=s.llm_thinking,
            fallback_text=s.llm_fallback_text,
        )


class ClaudeLLM(LLMProvider):
    def __init__(self, cfg: ClaudeConfig, client: Any = None) -> None:
        self.cfg = cfg
        # `client` can be injected (tests pass a fake with the same .messages.stream() surface).
        self._client = client or anthropic.AsyncAnthropic(
            api_key=cfg.api_key.get_secret_value(),
            max_retries=0,
            timeout=anthropic.Timeout(30.0, connect=5.0),  # per-chunk read limit once streaming
        )

    def _params(self, system: str, messages: list[dict]) -> dict:
        params: dict[str, Any] = {
            "model": self.cfg.model,
            "max_tokens": self.cfg.max_tokens,
            "system": system,
            "messages": messages,
        }
        if self.cfg.thinking == "disabled":
            params["thinking"] = {"type": "disabled"}
        elif self.cfg.thinking == "adaptive":
            params["thinking"] = {"type": "adaptive"}
        if self.cfg.effort:
            params["output_config"] = {"effort": self.cfg.effort}
        return params

    def _backoff_s(self, attempt: int, err: Exception) -> float:
        delay = min(self.cfg.retry_max_s, self.cfg.retry_base_s * 2 ** (attempt - 1))
        retry_after = getattr(getattr(err, "response", None), "headers", {}).get("retry-after")
        with contextlib.suppress(TypeError, ValueError):
            delay = max(delay, min(float(retry_after), self.cfg.retry_max_s))
        return delay * (0.8 + 0.4 * random.random())  # jitter

    async def stream(self, system: str, messages: list[dict], stats: LLMStats) -> AsyncIterator[str]:
        t0 = time.monotonic()
        params = self._params(system, messages)
        produced_text = False
        try:
            attempt = 0
            while True:
                attempt += 1
                stats.attempts = attempt
                got_first = False
                try:
                    # The timeout covers connecting AND waiting for the first token; it is
                    # switched off the moment the first token arrives.
                    async with asyncio.timeout(self.cfg.first_token_timeout_s) as deadline:
                        async with self._client.messages.stream(**params) as stream:
                            async for text in stream.text_stream:
                                if not got_first:
                                    got_first = True
                                    deadline.reschedule(None)
                                    stats.ttft_ms = (time.monotonic() - t0) * 1000
                                if text:
                                    produced_text = True
                                    yield text
                            final = await stream.get_final_message()
                    stats.stop_reason = getattr(final, "stop_reason", None)
                    usage = getattr(final, "usage", None)
                    stats.input_tokens = getattr(usage, "input_tokens", None)
                    stats.output_tokens = getattr(usage, "output_tokens", None)
                    stats.request_id = getattr(final, "_request_id", None)
                    if not produced_text:  # empty answer (e.g. a safeguard refusal): never go silent
                        stats.error = f"empty_response:{stats.stop_reason}"
                        break
                    if stats.stop_reason == "max_tokens":
                        log.warning("llm_answer_truncated", extra={"max_tokens": self.cfg.max_tokens})
                    return
                except TimeoutError:
                    if got_first:  # not the first-token timer (that is switched off by now)
                        stats.error = "TimeoutError"
                        log.error("llm_stream_broke_midway", extra={"error": stats.error})
                        return
                    stats.error = "FirstTokenTimeout"
                    log.warning("llm_first_token_timeout", extra={"timeout_s": self.cfg.first_token_timeout_s})
                    get_hub().provider_event("claude", "timeout")
                    break  # not retried: waiting again would double the silence
                except RETRYABLE as e:
                    stats.error = type(e).__name__
                    if got_first:  # tokens already reached the user: a retry would repeat them
                        log.error("llm_stream_broke_midway", extra={"error": stats.error})
                        return
                    if attempt > self.cfg.max_retries:
                        log.error("llm_retries_exhausted", extra={"error": stats.error, "attempts": attempt})
                        get_hub().provider_event("claude", "error")
                        break
                    delay = self._backoff_s(attempt, e)
                    log.warning("llm_retrying", extra={"error": stats.error, "attempt": attempt, "delay_s": round(delay, 2)})
                    get_hub().provider_event("claude", "reconnect")  # a retry of the request
                    await asyncio.sleep(delay)
                except anthropic.APIError as e:  # 400/401/403/404...: retrying cannot help
                    stats.error = type(e).__name__
                    log.error("llm_request_failed", extra={"error": stats.error, "status": getattr(e, "status_code", None)})
                    if got_first:
                        return
                    break

            # Only reached when no answer was produced: say something short instead of silence.
            stats.fallback = True
            yield self.cfg.fallback_text
        except (asyncio.CancelledError, GeneratorExit):
            stats.cancelled = True
            raise
        finally:
            stats.total_ms = (time.monotonic() - t0) * 1000
            if stats.ttft_ms is not None and stats.ttft_ms > SLOW_FIRST_TOKEN_MS:
                # the answer to "why was that turn slow?": attempts > 1 means retry backoff, otherwise Anthropic was slow
                log.warning("llm_slow_first_token", extra={
                    "ttft_ms": round(stats.ttft_ms), "attempts": stats.attempts, "request_id": stats.request_id,
                    "input_tokens": stats.input_tokens, "error": stats.error})
            log.info("llm_turn", extra={
                "model": self.cfg.model,
                "ttft_ms": None if stats.ttft_ms is None else round(stats.ttft_ms),
                "total_ms": round(stats.total_ms),
                "input_tokens": stats.input_tokens,
                "output_tokens": stats.output_tokens,
                "stop_reason": stats.stop_reason,
                "attempts": stats.attempts,
                "fallback": stats.fallback,
                "cancelled": stats.cancelled,
                "error": stats.error,
                "request_id": stats.request_id,
            })
