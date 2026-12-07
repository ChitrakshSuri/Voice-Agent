"""LIVE Claude test: runs ONLY with RUN_LIVE_TESTS=1 and ANTHROPIC_API_KEY set.

It makes ONE tiny streaming request (~30 input tokens, max 40 output tokens: a fraction of a cent).
It proves the request shape is accepted by the real API for the configured model
(thinking disabled + effort low, no sampling params) and that text streams.
"""
import asyncio
import os

import pytest
from pydantic import SecretStr

from app.providers.llm_base import LLMStats
from app.providers.llm_claude import ClaudeConfig, ClaudeLLM

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_LIVE_TESTS") != "1" or not os.environ.get("ANTHROPIC_API_KEY"),
    reason="live test skipped: set RUN_LIVE_TESTS=1 (and ANTHROPIC_API_KEY) to run it",
)


def test_live_streaming_reply_has_ttft_and_no_fallback():
    cfg = ClaudeConfig(api_key=SecretStr(os.environ["ANTHROPIC_API_KEY"]),
                       model=os.environ.get("LLM_MODEL", "claude-haiku-5-5"), max_tokens=40)

    async def go():
        stats = LLMStats()
        deltas = [d async for d in ClaudeLLM(cfg).stream(
            "You are a voice assistant. Answer in one short spoken sentence.",
            [{"role": "user", "content": "Say hello and tell me one fun fact about tea."}], stats)]
        return deltas, stats

    deltas, stats = asyncio.run(go())
    print(f"\nLIVE model={cfg.model} ttft_ms={stats.ttft_ms:.0f} total_ms={stats.total_ms:.0f} "
          f"tokens={stats.input_tokens}/{stats.output_tokens} text={''.join(deltas)!r}")
    assert not stats.fallback, stats.error
    assert len(deltas) >= 1 and "".join(deltas).strip()
    assert stats.ttft_ms is not None and stats.output_tokens
