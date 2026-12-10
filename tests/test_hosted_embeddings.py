"""Hosted Hugging Face embeddings (BAAI/bge-m3): the Hugging Face API is MOCKED here (no network, no token, no paid call, no model of any kind).
The tests prove behaviour: batching, bounded concurrency, retries/backoff/timeouts, response validation, configuration errors,
that no local model is ever loaded, and the database side (second 1024-dim column, resume, validation, rollback, no duplicates).
They do NOT prove the real service works: that needs a token and an endpoint/provider (see scripts/embedding_eval.py)."""
import asyncio
import json
import logging
import time
from types import SimpleNamespace

import numpy as np
import pytest

from app.config import Settings
from app.knowledge.embeddings import (EmbeddingConfigError, EmbeddingDimensionError, EmbeddingServiceError, HashEmbedder, HuggingFaceEmbedder,
                                      OnnxEmbedder, UnavailableEmbedder, make_embedder)
from app.knowledge.ingest import ingest_document
from app.knowledge.reembed import drop_old, embedding_status, reembed, validate
from app.knowledge.repository import vec_columns
from app.knowledge.service import KnowledgeService
from tests.test_knowledge import needs_db, with_kb

TOKEN = "hf_SECRETTOKEN123"
FAKE = HashEmbedder(1024)  # the "service": a deterministic 1024-dim function of the text, so queries and documents are comparable


class HTTPError(Exception):
    def __init__(self, status, headers=None):
        super().__init__(f"HTTP {status} for url https://api-inference.huggingface.co/?token={TOKEN}")  # real errors can echo request details
        self.response = SimpleNamespace(status_code=status, headers=headers or {})


class ReadTimeout(Exception):
    pass


class FakeClient:
    """Stands in for AsyncInferenceClient. `plan` is consumed per request: an exception to raise, a callable(batch) -> array, or None for a normal answer."""
    def __init__(self, plan=(), dim=1024, delay=0.0):
        self.plan, self.dim, self.delay, self.calls, self.inflight, self.max_inflight = list(plan), dim, delay, [], 0, 0

    async def feature_extraction(self, texts, model=None, **kw):
        self.calls.append({"n": len(texts), "model": model, "kw": kw})
        self.inflight += 1
        self.max_inflight = max(self.max_inflight, self.inflight)
        try:
            await asyncio.sleep(self.delay)
            step = self.plan.pop(0) if self.plan else None
            if isinstance(step, BaseException):
                raise step
            if callable(step):
                return step(texts)
            vecs = FAKE._one_many(texts) if hasattr(FAKE, "_one_many") else [FAKE._one(t) for t in texts]
            return np.array([v[:self.dim] + [0.0] * max(0, self.dim - len(v)) for v in vecs])
        finally:
            self.inflight -= 1


def hf(client, **kw):
    sleeps = []

    async def fake_sleep(s):
        sleeps.append(s)
    e = HuggingFaceEmbedder(TOKEN, "BAAI/bge-m3", kw.pop("dim", 1024), endpoint_url="https://endpoint.test", client=client, sleep=fake_sleep, **kw)
    e.sleeps = sleeps
    return e


def run(coro):
    return asyncio.run(coro)


# ---------------------------------------------------------------- embedding behaviour
def test_single_text_and_batch_embeddings_are_normalised_ordered_and_the_right_width():
    c = FakeClient()
    e = hf(c, batch_size=3)
    (one,) = run(e.embed(["hello world"]))
    assert len(one) == 1024 and abs(sum(x * x for x in one) - 1) < 1e-6
    texts = [f"text number {i}" for i in range(10)]
    vecs = run(e.embed(texts))
    assert len(vecs) == 10 and all(len(v) == 1024 for v in vecs)
    assert [x["n"] for x in c.calls[1:]] == [3, 3, 3, 1]  # batched
    assert vecs[7] == run(e.embed([texts[7]]))[0]  # order preserved across batches: text 7 is text 7
    assert run(e.embed([])) == [] and e.model_id == "hf:BAAI/bge-m3:1024"
    (empty,) = run(e.embed([""]))  # services reject empty strings: sent as a space
    assert c.calls[-1]["n"] == 1 and len(empty) == 1024


def test_queries_and_documents_use_the_same_model_without_an_instruction_prefix():
    c = FakeClient()
    e = hf(c)
    d, q = run(e.embed(["same sentence"]))[0], run(e.embed_queries(["same sentence"]))[0]
    assert d == q  # compatible: one space, no query prefix
    assert all(call["model"] is None for call in c.calls)  # an endpoint serves one model: no model argument


def test_concurrency_is_bounded_and_every_batch_is_sent():
    c = FakeClient(delay=0.02)
    e = hf(c, batch_size=2, concurrency=3)
    vecs = run(e.embed([f"t{i}" for i in range(20)]))
    assert len(vecs) == 20 and len(c.calls) == 10 and 1 < c.max_inflight <= 3


def test_rate_limits_and_server_errors_retry_with_exponential_backoff_and_retry_after():
    c = FakeClient([HTTPError(429, {"retry-after": "7"}), HTTPError(503), HTTPError(502)])
    e = hf(c, max_retries=5, backoff_s=1.0)
    assert len(run(e.embed(["x"]))[0]) == 1024
    assert e.sleeps == [7.0, 2.0, 4.0]  # Retry-After wins over the 1 s backoff; then 2 s, 4 s
    s = e.stats()
    assert s["requests"] == 4 and s["retries"] == 3 and s["failures"] == 0 and s["request_ms_p95"] is not None


def test_timeouts_and_connection_errors_are_retried_then_reported_without_leaking_details():
    e = hf(FakeClient([ReadTimeout("took too long"), ReadTimeout("again")]), max_retries=3)
    assert len(run(e.embed(["x"]))[0]) == 1024 and e.stats()["retries"] == 2
    e2 = hf(FakeClient([ReadTimeout("t")] * 10), max_retries=2)
    with pytest.raises(EmbeddingServiceError) as err:
        run(e2.embed(["x"]))
    assert "3 attempts" in str(err.value) and TOKEN not in str(err.value) and e2.stats()["failures"] == 1 and e2.stats()["retries"] == 2
    # the client's own per-request timeout is a backstop: a hung call times out and is retried
    slow = hf(FakeClient(delay=10), timeout_s=0.05, max_retries=0)
    slow.timeout_s = -4.95  # wait_for(timeout_s + 5) = 0.05 s
    with pytest.raises(EmbeddingServiceError):
        run(slow.embed(["x"]))


def test_credentials_and_missing_endpoint_are_configuration_errors_not_retried():
    for status, hint in ((401, "HF_TOKEN"), (403, "HF_TOKEN"), (404, "HF_EMBEDDING_ENDPOINT_URL")):
        c = FakeClient([HTTPError(status)] * 3)
        e = hf(c)
        with pytest.raises(EmbeddingConfigError) as err:
            run(e.embed(["x"]))
        assert hint in str(err.value) and TOKEN not in str(err.value) and len(c.calls) == 1 and e.sleeps == []
    c = FakeClient([HTTPError(400)] * 3)  # a bad request is not transient
    with pytest.raises(EmbeddingServiceError):
        run(hf(c).embed(["x"]))
    assert len(c.calls) == 1


def test_a_malformed_or_wrong_width_response_is_rejected():
    def case(arr_fn, exc):
        with pytest.raises(exc) as err:
            run(hf(FakeClient([arr_fn])).embed(["a", "b"]))
        return str(err.value)
    assert "EMBEDDING_DIM" in case(lambda t: np.ones((2, 384)), EmbeddingDimensionError)  # BGE-small width where 1024 was configured
    assert "1 vectors for 2" in case(lambda t: np.ones((1, 1024)), EmbeddingServiceError)
    assert "token-level" in case(lambda t: np.ones((2, 5, 1024)), EmbeddingServiceError)
    assert "non-finite" in case(lambda t: np.full((2, 1024), np.nan), EmbeddingServiceError)
    # a single pooled vector for a single text is accepted
    assert len(run(hf(FakeClient([lambda t: np.ones(1024)])).embed(["a"]))[0]) == 1024


def test_the_dimension_probe_reports_the_width_the_service_really_produces():
    assert run(hf(FakeClient()).probe()) == 1024
    with pytest.raises(EmbeddingDimensionError):
        run(hf(FakeClient(dim=768)).probe())  # EMBEDDING_DIM says 1024, the service says 768


def test_a_failure_in_one_batch_cancels_the_rest_and_nothing_partial_is_returned():
    c = FakeClient([None, HTTPError(400)], delay=0.01)
    with pytest.raises(EmbeddingServiceError):
        run(hf(c, batch_size=1, concurrency=2).embed(["a", "b", "c", "d"]))


# ---------------------------------------------------------------- configuration
def test_missing_configuration_names_what_is_missing_and_never_falls_back_to_a_local_model(monkeypatch):
    loaded = []
    monkeypatch.setattr(OnnxEmbedder, "__init__", lambda *a, **k: loaded.append("onnx"))
    for kw, missing in (({}, ["HF_TOKEN", "HF_EMBEDDING_ENDPOINT_URL"]), ({"hf_token": TOKEN}, ["HF_EMBEDDING_ENDPOINT_URL"]),
                        ({"hf_embedding_endpoint_url": "https://e.test"}, ["HF_TOKEN"])):
        with pytest.raises(EmbeddingConfigError) as err:
            make_embedder(Settings(_env_file=None, embedding_provider="huggingface", embedding_dim=1024, **kw))
        assert all(m in str(err.value) for m in missing) and TOKEN not in str(err.value)
    assert loaded == []  # no fallback to the local embedder
    u = UnavailableEmbedder(1024, "HF_TOKEN missing")
    with pytest.raises(EmbeddingConfigError):
        run(u.embed_queries(["x"]))


def test_endpoint_and_provider_routes_build_the_hosted_client_and_the_token_never_appears_in_logs_or_repr(monkeypatch, caplog):
    made = []

    class Spy:
        def __init__(self, *a, **kw):
            made.append((a, kw))

        async def feature_extraction(self, texts, model=None, **kw):
            return np.ones((len(texts), 1024))
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "AsyncInferenceClient", Spy)
    caplog.set_level(logging.DEBUG)
    ep = make_embedder(Settings(_env_file=None, embedding_provider="huggingface", embedding_dim=1024, hf_token=TOKEN, hf_embedding_endpoint_url="https://e.test"))
    pr = make_embedder(Settings(_env_file=None, embedding_provider="huggingface", embedding_dim=1024, hf_token=TOKEN, hf_embedding_provider="deepinfra"))
    run(ep.embed(["a"]))
    run(pr.embed(["a"]))
    assert made[0][1]["model"] == "https://e.test" and "provider" not in made[0][1]  # dedicated endpoint route
    assert made[1][1]["provider"] == "deepinfra" and pr._model_arg == "BAAI/bge-m3"  # Inference Providers route names the model
    assert TOKEN not in caplog.text and TOKEN not in repr(Settings(_env_file=None, hf_token=TOKEN)) and TOKEN not in json.dumps(ep.stats())


def test_no_local_model_is_loaded_or_downloaded_for_hosted_embeddings(monkeypatch):
    import onnxruntime
    import tokenizers

    def boom(*a, **k):
        raise AssertionError("a local model was loaded")
    monkeypatch.setattr(onnxruntime, "InferenceSession", boom)
    monkeypatch.setattr(tokenizers.Tokenizer, "from_file", boom)
    monkeypatch.setattr(OnnxEmbedder, "__init__", boom)
    e = hf(FakeClient())
    assert len(run(e.embed(["hello"]))[0]) == 1024 and run(e.embed_queries(["q"])) and not hasattr(e, "_sess")


# ---------------------------------------------------------------- database: second column, resume, validation, rollback
DOCS = {f"doc{i}.md": f"# Doc {i}\n\n" + " ".join(f"alpha{i} beta{i} gamma{i} word{j}" for j in range(40)) for i in range(4)}


async def seed_docs(kb, embedder):
    for name, text in DOCS.items():
        await ingest_document(kb.repo, embedder, data=text.encode(), filename=name, source_uri=f"test:{name}", visibility="private")


@needs_db
def test_migration_adds_a_second_column_and_hosted_vectors_never_mix_with_the_old_ones(tmp_path):
    async def fn(kb):
        old = HashEmbedder(384)
        await seed_docs(kb, old)  # the existing 384-dim index
        n = await kb.repo.count_chunks()
        new = hf(FakeClient())
        assert vec_columns(384) == ("embedding", "embedding_model") and vec_columns(1024) == ("embedding_1024", "embedding_model_1024")
        pre = await embedding_status(kb.repo, new)
        res = await reembed(kb.repo, new)
        post = await embedding_status(kb.repo, new)
        # both indexes exist side by side; each search sees only its own model's vectors
        q_old, q_new = (await old.embed_queries(["alpha2 beta2"]))[0], (await new.embed_queries(["alpha2 beta2"]))[0]
        s_old = await kb.repo.search_vector(q_old, 3, old.model_id, public_only=False)
        s_new = await kb.repo.search_vector(q_new, 3, new.model_id, public_only=False)
        crossed = await kb.repo.search_vector(q_new, 3, old.model_id, public_only=False)  # new-width query against the old model id: nothing
        legacy_left = await kb.repo._val("SELECT count(*) FROM knowledge_chunks WHERE embedding IS NOT NULL AND embedding_model = $1", old.model_id)
        return n, pre, res, post, s_old, s_new, crossed, legacy_left, await kb.repo.count_chunks()
    n, pre, res, post, s_old, s_new, crossed, legacy_left, n_after = with_kb(tmp_path, fn, seed=False)
    assert pre["pending"] == n and pre["vector_column"] == "embedding_1024" and pre["dimension_mismatch"] is False
    assert res["re_embedded"] == n and res["remaining"] == 0 and post["pending"] == 0 and res["service"]["requests"] >= 1
    assert s_old and s_new and s_old[0]["source_uri"] == s_new[0]["source_uri"] == "test:doc2.md"
    assert crossed == [] and legacy_left == n and n_after == n  # old vectors untouched, chunks not duplicated


@needs_db
def test_an_interrupted_reindex_resumes_where_it_stopped_without_duplicates_or_restarting(tmp_path):
    async def fn(kb):
        await seed_docs(kb, HashEmbedder(384))
        n = await kb.repo.count_chunks()
        flaky = hf(FakeClient([None, HTTPError(400)]), batch_size=2, concurrency=1, max_retries=0)  # batch 1 succeeds, batch 2 is rejected
        progress = []
        with pytest.raises(EmbeddingServiceError):
            await reembed(kb.repo, flaky, batch=2, progress=progress.append)
        left = await kb.repo.count_pending(flaky.model_id, 1024)
        good = hf(FakeClient())
        res = await reembed(kb.repo, good, batch=2)
        return n, left, res, await kb.repo.count_chunks(), progress
    n, left, res, n_after, progress = with_kb(tmp_path, fn, seed=False)
    assert 0 < left < n and progress and progress[0]["done"] == 2  # the first batch was committed before the failure
    assert res["re_embedded"] == left and res["remaining"] == 0 and n_after == n  # only the remainder was embedded


@needs_db
def test_validation_gates_dropping_the_old_vectors_and_rollback_stays_possible_until_then(tmp_path):
    async def fn(kb):
        old = HashEmbedder(384)
        await seed_docs(kb, old)
        new = hf(FakeClient())
        with pytest.raises(RuntimeError, match="refusing"):
            await drop_old(kb.repo, new)  # nothing re-embedded yet: the new index does not validate
        await reembed(kb.repo, new)
        rep = await validate(kb.repo, new, sample=8)
        rollback_hits = await kb.repo.search_vector((await old.embed_queries(["alpha1"]))[0], 2, old.model_id, public_only=False)
        dropped = await drop_old(kb.repo, new)
        after = await kb.repo.search_vector((await new.embed_queries(["alpha1 beta1"]))[0], 2, new.model_id, public_only=False)
        gone = await kb.repo.search_vector((await old.embed_queries(["alpha1"]))[0], 2, old.model_id, public_only=False)
        return rep, rollback_hits, dropped, after, gone, await kb.repo.count_chunks()
    rep, rollback_hits, dropped, after, gone, n = with_kb(tmp_path, fn, seed=False)
    assert rep["ok"] and rep["pending"] == 0 and rep["service_dim"] == 1024 and rep["self_retrieval_exact"].split("/")[0] == rep["self_retrieval_exact"].split("/")[1] and rep["duplicate_content_ties"] == 0
    assert rollback_hits  # until dropped, the old index still answers
    assert dropped["cleared_chunks"] == n and after and gone == []  # new index works, old vectors removed, chunks kept


@needs_db
def test_new_documents_ingested_with_the_hosted_embedder_use_the_new_column_and_unchanged_ones_are_skipped(tmp_path):
    async def fn(kb):
        new = hf(FakeClient())
        await seed_docs(kb, new)
        calls = len(new._client.calls)
        again = await ingest_document(kb.repo, new, data=DOCS["doc1.md"].encode(), filename="doc1.md", source_uri="test:doc1.md", visibility="private")
        row = await kb.repo._fetch("SELECT count(*) FILTER (WHERE embedding_1024 IS NOT NULL) AS n, count(*) FILTER (WHERE embedding IS NOT NULL) AS legacy FROM knowledge_chunks")
        return again, len(new._client.calls) - calls, row[0], await kb.repo.count_chunks()
    again, extra_calls, row, n = with_kb(tmp_path, fn, seed=False)
    assert again["status"] == "unchanged" and extra_calls == 0  # no re-embedding of an unchanged document
    assert row["n"] == n and row["legacy"] == 0


@needs_db
def test_search_falls_back_to_full_text_when_the_hosted_service_is_unavailable(tmp_path):
    async def fn(kb):
        await seed_docs(kb, HashEmbedder(384))
        svc = KnowledgeService(kb.repo, UnavailableEmbedder(1024, "HF_TOKEN missing"), top_k=3)
        return await svc.search("alpha2", public_only=False)
    hits = with_kb(tmp_path, fn, seed=False)
    assert hits and hits[0]["source_uri"] == "test:doc2.md"  # keyword retrieval keeps working; no local model was used
