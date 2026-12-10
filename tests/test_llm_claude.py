"""ClaudeLLM against a fake Anthropic client: no network, no API key."""
import asyncio
import logging

import pytest
from pydantic import SecretStr

from app.providers.llm_base import LLMStats
from app.providers.llm_claude import DEFAULT_FALLBACK, ClaudeConfig, ClaudeLLM
from tests.fake_claude import (
    EnterError, FakeAnthropic, bad_request, connection_error, overloaded, rate_limit, server_error)

KEY = "sk-ant-TEST-SECRET-KEY-123"
SYSTEM = "You are a voice assistant."
MESSAGES = [{"role": "user", "content": "hello there"}]


def make(client, **kw):
    kw.setdefault("retry_base_s", 0.01)
    kw.setdefault("retry_max_s", 0.05)
    return ClaudeLLM(ClaudeConfig(api_key=SecretStr(KEY), **kw), client=client)


def run(coro):
    async def guarded():
        return await asyncio.wait_for(coro, timeout=15)
    return asyncio.run(guarded())


async def collect(llm, stats=None):
    stats = stats or LLMStats()
    return [t async for t in llm.stream(SYSTEM, MESSAGES, stats)], stats


class Records(logging.Handler):
    def __init__(self):
        super().__init__()
        self.records = []

    def emit(self, record):
        self.records.append(record)

    def find(self, event):
        return [r for r in self.records if r.getMessage() == event]


@pytest.fixture
def logs():
    h = Records()
    root = logging.getLogger()
    root.addHandler(h)
    old = root.level
    root.setLevel(logging.DEBUG)
    yield h
    root.removeHandler(h)
    root.setLevel(old)


def test_normal_stream_yields_deltas_in_order_and_records_metrics(logs):
    client = FakeAnthropic(["Hel", "lo ", "there."], usage=(21, 9))
    deltas, stats = run(collect(make(client)))
    assert deltas == ["Hel", "lo ", "there."]
    assert stats.attempts == 1 and not stats.fallback and not stats.cancelled
    assert (stats.input_tokens, stats.output_tokens, stats.stop_reason) == (21, 9, "end_turn")
    assert stats.ttft_ms is not None and stats.ttft_ms <= stats.total_ms
    turn = logs.find("llm_turn")[0]  # one metrics line per turn
    assert (turn.input_tokens, turn.output_tokens, turn.attempts) == (21, 9, 1)
    assert turn.ttft_ms is not None and turn.total_ms is not None


def test_request_uses_voice_settings_and_no_rejected_sampling_params():
    client = FakeAnthropic(["ok"])
    run(collect(make(client)))
    p = client.calls[0]
    assert p["model"] == "claude-haiku-5-5" and p["max_tokens"] == 300
    assert p["system"] == SYSTEM and p["messages"] == MESSAGES
    assert p["thinking"] == {"type": "disabled"}  # Haiku 5.5 thinks by default: slower first word
    assert p["output_config"] == {"effort": "low"}
    for rejected in ("temperature", "top_p", "top_k"):  # Haiku 5.5 answers these with HTTP 400
        assert rejected not in p


def test_thinking_and_effort_are_configurable():
    client = FakeAnthropic(["ok"])
    run(collect(make(client, thinking="omit", effort=None, model="claude-sonnet-5-5", max_tokens=99)))
    p = client.calls[0]
    assert "thinking" not in p and "output_config" not in p
    assert (p["model"], p["max_tokens"]) == ("claude-sonnet-5-5", 99)


def test_cancel_mid_stream_stops_immediately_and_closes_the_stream(logs):
    client = FakeAnthropic(["Sure, ", 30, "never sent"])  # 30 s pause after the first words

    async def main():
        llm, stats, got = make(client), LLMStats(), []

        async def consume():
            async for t in llm.stream(SYSTEM, MESSAGES, stats):
                got.append(t)

        task = asyncio.create_task(consume())
        while not got:
            await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return got, stats

    got, stats = run(main())
    assert got == ["Sure, "]
    assert stats.cancelled and not stats.fallback  # cancelled is not an error: no fallback line
    assert client.closed_streams == 1  # the HTTP stream was released
    assert logs.find("llm_turn")[0].cancelled is True  # still logged


def test_closing_the_generator_early_also_cancels_cleanly():
    client = FakeAnthropic(["a", "b", "c"])

    async def main():
        stats = LLMStats()
        gen = make(client).stream(SYSTEM, MESSAGES, stats)
        first = await gen.__anext__()
        await gen.aclose()
        return first, stats

    first, stats = run(main())
    assert first == "a" and stats.cancelled and client.closed_streams == 1


def test_first_token_timeout_gives_fallback_and_is_not_retried():
    client = FakeAnthropic([5, "too late"])  # first token would arrive after 5 s
    deltas, stats = run(collect(make(client, first_token_timeout_s=0.15)))
    assert deltas == [DEFAULT_FALLBACK]
    assert stats.fallback and stats.error == "FirstTokenTimeout"
    assert stats.attempts == 1 and len(client.calls) == 1


def test_timeout_only_applies_before_the_first_token():
    client = FakeAnthropic(["fast start", 0.4, " slow rest"])  # 0.4 s gap AFTER the first token
    deltas, stats = run(collect(make(client, first_token_timeout_s=0.15)))
    assert deltas == ["fast start", " slow rest"] and not stats.fallback


@pytest.mark.parametrize("make_error", [rate_limit, overloaded, server_error, connection_error])
def test_retries_retryable_errors_before_first_token_then_succeeds(make_error, logs):
    client = FakeAnthropic([EnterError(make_error())], ["Second try works."])
    deltas, stats = run(collect(make(client)))
    assert deltas == ["Second try works."]
    assert stats.attempts == 2 and not stats.fallback
    assert logs.find("llm_retrying")


def test_error_raised_during_iteration_before_any_text_is_also_retried():
    client = FakeAnthropic([rate_limit()], ["ok now"])
    deltas, stats = run(collect(make(client)))
    assert deltas == ["ok now"] and stats.attempts == 2


def test_retry_exhausted_speaks_the_fallback_line():
    client = FakeAnthropic([EnterError(rate_limit())])  # fails every time
    deltas, stats = run(collect(make(client, max_retries=2)))
    assert deltas == ["Sorry, I had trouble with that. Could you say it again?"]
    assert stats.fallback and stats.attempts == 3  # first try + at most two retries
    assert len(client.calls) == 3


def test_max_retries_is_configurable():
    client = FakeAnthropic([EnterError(overloaded())])
    _, stats = run(collect(make(client, max_retries=0)))
    assert stats.attempts == 1 and stats.fallback


def test_never_retries_after_the_first_token():
    client = FakeAnthropic(["Hel", rate_limit()], ["Hello again"])  # 2nd script must NOT be used
    deltas, stats = run(collect(make(client)))
    assert deltas == ["Hel"]  # the user would hear a repeat if we retried
    assert not stats.fallback and stats.error == "RateLimitError" and stats.attempts == 1
    assert len(client.calls) == 1


def test_non_retryable_errors_fall_back_immediately():
    client = FakeAnthropic([EnterError(bad_request())], ["unused"])
    deltas, stats = run(collect(make(client)))
    assert deltas == [DEFAULT_FALLBACK] and stats.attempts == 1 and stats.error == "BadRequestError"


def test_empty_answer_never_means_silence():
    client = FakeAnthropic([], stop_reason="refusal")
    deltas, stats = run(collect(make(client)))
    assert deltas == [DEFAULT_FALLBACK] and stats.fallback and stats.error.startswith("empty_response")


def test_custom_fallback_text():
    client = FakeAnthropic([EnterError(bad_request())])
    deltas, _ = run(collect(make(client, fallback_text="Maaf kijiye, phir se boliye.")))
    assert deltas == ["Maaf kijiye, phir se boliye."]


def test_api_key_is_never_in_repr_or_logs(logs):
    client = FakeAnthropic([EnterError(rate_limit())])
    cfg = ClaudeConfig(api_key=SecretStr(KEY), retry_base_s=0.01)
    assert KEY not in repr(cfg) and KEY not in str(cfg)
    run(collect(ClaudeLLM(cfg, client=client)))
    dump = "\n".join(f"{r.getMessage()} {r.__dict__}" for r in logs.records)
    assert KEY not in dump


def test_a_slow_first_token_is_logged_with_attempts_and_request_id(logs, monkeypatch):
    """Phase 10.1: the next 5-second outlier explains itself (retry backoff vs a slow service)."""
    import app.providers.llm_claude as mod
    monkeypatch.setattr(mod, "SLOW_FIRST_TOKEN_MS", 0)
    deltas, stats = run(collect(make(FakeAnthropic([EnterError(overloaded())], ["Second try works."]))))
    (slow,) = logs.find("llm_slow_first_token")
    assert slow.attempts == 2 and slow.ttft_ms >= 0 and "request_id" in vars(slow)


def test_a_normal_first_token_does_not_warn(logs):
    run(collect(make(FakeAnthropic(["Hello."]))))
    assert not logs.find("llm_slow_first_token")
