"""A fake of the Anthropic async client's `messages.stream()` surface. No network, no key.

Each call to client.messages.stream(...) consumes one "script": a list of steps run in order
while the caller iterates `stream.text_stream`:
    "text"                 -> yield that text delta
    0.5 (a float)          -> sleep that many seconds (to simulate a slow API)
    an Exception instance  -> raise it (like a mid-stream API error)
    EnterError(exc)        -> raise when the stream is OPENED (like a connection / HTTP error)
"""
import asyncio
from types import SimpleNamespace

import anthropic
import httpx2


class EnterError:
    def __init__(self, exc):
        self.exc = exc


def _request():
    return httpx2.Request("POST", "https://api.anthropic.com/v1/messages")


def status_error(cls, code, retry_after="0"):
    resp = httpx2.Response(code, request=_request(), headers={"retry-after": retry_after})
    return cls("simulated", response=resp, body=None)


def rate_limit():
    return status_error(anthropic.RateLimitError, 429)


def overloaded():
    return status_error(anthropic.OverloadedError, 529)


def server_error():
    return status_error(anthropic.InternalServerError, 500)


def bad_request():
    return status_error(anthropic.BadRequestError, 400)


def connection_error():
    return anthropic.APIConnectionError(request=_request())


class FakeStream:
    def __init__(self, script, owner, usage=(21, 9), stop_reason="end_turn"):
        self.script, self.owner, self.usage, self.stop_reason = script, owner, usage, stop_reason
        self.closed = False

    async def __aenter__(self):
        if self.script and isinstance(self.script[0], EnterError):
            raise self.script[0].exc
        return self

    async def __aexit__(self, *exc):
        self.closed = True  # the real SDK closes the HTTP stream here
        self.owner.closed_streams += 1
        return False

    @property
    def text_stream(self):
        async def gen():
            for step in self.script:
                if isinstance(step, EnterError):
                    continue
                if isinstance(step, Exception):
                    raise step
                if isinstance(step, (int, float)):
                    await asyncio.sleep(step)
                else:
                    yield step
        return gen()

    async def get_final_message(self):
        return SimpleNamespace(
            stop_reason=self.stop_reason,
            usage=SimpleNamespace(input_tokens=self.usage[0], output_tokens=self.usage[1]),
            _request_id="req_fake",
        )


class FakeAnthropic:
    def __init__(self, *scripts, **stream_kw):
        self.scripts = list(scripts)
        self.stream_kw = stream_kw
        self.calls: list[dict] = []
        self.closed_streams = 0
        self.messages = self  # client.messages.stream(...)

    def stream(self, **params):
        self.calls.append(params)
        script = self.scripts.pop(0) if len(self.scripts) > 1 else self.scripts[0]
        return FakeStream(script, self, **self.stream_kw)
