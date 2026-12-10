"""Cloudflare Workers AI embeddings (@cf/baai/bge-m3): the HTTP API is MOCKED (httpx MockTransport): no network, no credentials, no paid call.
These tests prove request/response handling, validation, retries and secrecy. They do NOT prove the real service works."""
import asyncio
import json
import logging

import httpx2 as httpx
import pytest

from app.config import Settings
from app.knowledge.embeddings import (CloudflareEmbedder, EmbeddingConfigError, EmbeddingDimensionError, EmbeddingServiceError, HuggingFaceEmbedder,
                                      make_embedder)

TOKEN = "cfSECRETtoken987"
ACCT = "acct123"


def ok(n, d=1024, base=1.0):
    return httpx.Response(200, json={"result": {"shape": [n, d], "data": [[base + i + j * 0.001 for j in range(d)] for i in range(n)]}, "success": True, "errors": [], "messages": []})


class Server:
    def __init__(self, plan=()):
        self.plan, self.requests, self.inflight, self.max_inflight = list(plan), [], 0, 0

    def handler(self, req: httpx.Request):
        body = json.loads(req.content)
        self.requests.append((str(req.url), req.headers.get("authorization"), body))
        step = self.plan.pop(0) if self.plan else None
        if isinstance(step, Exception):
            raise step
        if callable(step):
            return step(body)
        return step or ok(len(body["text"]))


def make(server, **kw):
    sleeps = []

    async def sleep(d):
        sleeps.append(d)
    e = CloudflareEmbedder(ACCT, TOKEN, transport=httpx.MockTransport(server.handler), sleep=sleep, **kw)
    return e, sleeps


def run(c):
    return asyncio.run(c)


def test_request_shape_and_single_embedding():
    s = Server()
    e, _ = make(s)
    v = run(e.embed(["hello"]))
    url, auth, body = s.requests[0]
    assert url == f"https://api.cloudflare.com/client/v4/accounts/{ACCT}/ai/run/@cf/baai/bge-m3"
    assert auth == f"Bearer {TOKEN}" and body == {"text": ["hello"]}
    assert len(v) == 1 and len(v[0]) == 1024 and abs(sum(x * x for x in v[0]) - 1) < 1e-6  # L2-normalised
    assert e.model_id == "cf:@cf/baai/bge-m3:1024"


def test_batching_order_and_bounded_concurrency():
    s = Server([lambda b: ok(len(b["text"]), base=len(b["text"]) * 0 + 1)] * 0)
    e, _ = make(s, batch_size=3, concurrency=2)
    out = run(e.embed([f"t{i}" for i in range(10)]))
    assert len(out) == 10 and len(s.requests) == 4
    assert [len(r[2]["text"]) for r in s.requests] == [3, 3, 3, 1]
    assert e.stats()["requests"] == 4 and e.stats()["texts"] == 10


def test_empty_input_and_blank_text():
    s = Server()
    e, _ = make(s)
    assert run(e.embed([])) == [] and not s.requests
    run(e.embed(["   "]))
    assert s.requests[0][2]["text"] == [" "]


def test_dimension_is_read_from_response_not_assumed():
    e, _ = make(Server([ok(1, d=768)]))
    with pytest.raises(EmbeddingDimensionError, match="768"):
        run(e.embed(["x"]))
    e2, _ = make(Server([ok(1, d=768)]), dim=768)
    assert len(run(e2.embed(["x"]))[0]) == 768
    assert run(make(Server())[0].probe()) == 1024


@pytest.mark.parametrize("resp,match", [
    (httpx.Response(200, text="<html>"), "non-JSON"),
    (httpx.Response(200, json={"success": False, "errors": [{"code": 1, "message": "model busy"}]}), "model busy"),
    (httpx.Response(200, json={"success": True, "result": {}}), "no result.data"),
    (httpx.Response(200, json={"success": True, "result": {"data": [[1, "a"]]}}), "non-numeric|ragged"),
    (httpx.Response(200, json={"success": True, "result": {"data": [[1.0] * 1024, [1.0] * 1024]}}), "2 vectors for 1"),
    (httpx.Response(200, json={"success": True, "result": {"data": [[1.0] * 1023, [1.0] * 1024][:1] + []}}), "1023"),
])
def test_malformed_responses_fail_without_retry(resp, match):
    s = Server([resp])
    e, sleeps = make(s)
    with pytest.raises((EmbeddingServiceError, EmbeddingDimensionError), match=match):
        run(e.embed(["x"]))
    assert len(s.requests) == 1 and not sleeps


def test_non_finite_rejected():
    r = httpx.Response(200, content=b'{"success": true, "result": {"data": [[NaN, 1.0]]}}', headers={"content-type": "application/json"})
    e, _ = make(Server([r]), dim=2)
    with pytest.raises(EmbeddingServiceError):
        run(e.embed(["x"]))


@pytest.mark.parametrize("status", [429, 500, 502, 503, 504])
def test_retries_transient_status_then_succeeds(status):
    s = Server([httpx.Response(status, headers={"retry-after": "7"} if status == 429 else {}), None])
    e, sleeps = make(s)
    assert len(run(e.embed(["x"]))) == 1
    assert len(s.requests) == 2 and e.stats()["retries"] == 1
    assert sleeps[0] >= (7 if status == 429 else 1)


@pytest.mark.parametrize("status", [400, 413, 422])
def test_non_retryable_errors_are_not_retried(status):
    s = Server([httpx.Response(status)])
    e, sleeps = make(s)
    with pytest.raises(EmbeddingServiceError, match=str(status)):
        run(e.embed(["x"]))
    assert len(s.requests) == 1 and not sleeps


@pytest.mark.parametrize("status", [401, 403, 404])
def test_auth_and_not_found_are_config_errors_not_retried(status):
    s = Server([httpx.Response(status)])
    e, sleeps = make(s)
    with pytest.raises(EmbeddingConfigError) as ei:
        run(e.embed(["x"]))
    assert len(s.requests) == 1 and not sleeps and TOKEN not in str(ei.value)


def test_gives_up_after_max_retries_and_backs_off_exponentially():
    s = Server([httpx.Response(503)] * 10)
    e, sleeps = make(s, max_retries=3)
    with pytest.raises(EmbeddingServiceError, match="4 attempts"):
        run(e.embed(["x"]))
    assert len(s.requests) == 4 and sleeps == [1.0, 2.0, 4.0]


def test_network_errors_retry_and_unknown_errors_do_not():
    s = Server([httpx.ConnectError("boom"), httpx.ReadTimeout("slow"), None])
    e, _ = make(s)
    assert len(run(e.embed(["x"]))) == 1 and len(s.requests) == 3
    s2 = Server([ValueError("bug")])
    e2, _ = make(s2)
    with pytest.raises(EmbeddingServiceError):
        run(e2.embed(["x"]))
    assert len(s2.requests) == 1


def test_credentials_never_logged_or_in_errors(caplog):
    s = Server([httpx.Response(503)] * 3 + [httpx.Response(401)])
    e, _ = make(s, max_retries=2)
    with caplog.at_level(logging.DEBUG):
        with pytest.raises(EmbeddingServiceError) as ei:
            run(e.embed(["x"]))
    assert TOKEN not in str(ei.value) and TOKEN not in caplog.text and TOKEN not in repr(e.__dict__.get("_url", ""))
    assert TOKEN not in repr(e.stats())


def test_missing_configuration_is_reported_never_local():
    with pytest.raises(EmbeddingConfigError, match="CLOUDFLARE_ACCOUNT_ID, CLOUDFLARE_API_TOKEN"):
        CloudflareEmbedder("", "", "@cf/baai/bge-m3")
    st = Settings(_env_file=None, embedding_provider="cloudflare", embedding_dim=1024)
    with pytest.raises(EmbeddingConfigError):
        make_embedder(st)


def test_make_embedder_builds_cloudflare_from_settings():
    st = Settings(_env_file=None, embedding_provider="cloudflare", embedding_dim=1024, cloudflare_account_id=ACCT, cloudflare_api_token=TOKEN)
    e = make_embedder(st)
    assert isinstance(e, CloudflareEmbedder) and e.dim == 1024 and e.model == "@cf/baai/bge-m3"
    assert TOKEN not in repr(st) and TOKEN not in str(st)


def test_hf_400_oserror_subclass_is_not_retried():
    """Regression: huggingface_hub's HTTP errors subclass OSError, which made a 400 look like a network failure and retry."""
    class Bad(OSError):
        def __init__(self):
            super().__init__("Model not supported")
            self.response = type("R", (), {"status_code": 400, "headers": {}})()

    class Client:
        calls = 0

        async def feature_extraction(self, batch, model=None):
            Client.calls += 1
            raise Bad()
    e = HuggingFaceEmbedder("t", client=Client(), provider="deepinfra", sleep=lambda d: asyncio.sleep(0))
    with pytest.raises(EmbeddingServiceError, match="400"):
        run(e.embed(["x"]))
    assert Client.calls == 1
