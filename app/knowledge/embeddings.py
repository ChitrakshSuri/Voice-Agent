"""Embedding providers. The provider is configurable (EMBEDDING_PROVIDER); the vector column is 384 wide,
so a real provider must be asked for 384 dimensions (EMBEDDING_DIM)."""
import asyncio
import hashlib
import math
import re
import time
from pathlib import Path
from typing import Protocol

import httpx2 as httpx

from app.utils.logging import get_logger

log = get_logger("knowledge.embeddings")

TOKEN = re.compile(r"[a-z0-9][a-z0-9+#.\-]*")


def tokens(text: str) -> list[str]:
    return [t.strip(".-") for t in TOKEN.findall(text.lower()) if t.strip(".-")]


class Embedder(Protocol):
    """`model_id` identifies the vector space. Vectors of different model_ids are never compared: every stored chunk
    records the model_id that produced it, and search only looks at chunks of the current one."""
    dim: int
    model_id: str

    async def embed(self, texts: list[str]) -> list[list[float]]: ...          # documents / passages

    async def embed_queries(self, texts: list[str]) -> list[list[float]]: ...  # search queries (some models want a prefix)


class HashEmbedder:
    """Deterministic, offline, free: hashed bag of words + bigrams (the 'hashing trick'). It captures word overlap,
    not meaning, so it is a baseline: hybrid retrieval leans on full-text search for exact terms. Use a real
    embedding model (EMBEDDING_PROVIDER=openai) for genuine semantic similarity."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim
        self.model_id = f"hash-v1-{dim}"

    def _one(self, text: str) -> list[float]:
        toks = tokens(text)
        grams = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
        vec = [0.0] * self.dim
        for g in grams:
            h = int.from_bytes(hashlib.blake2b(g.encode(), digest_size=8).digest(), "little")
            vec[h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._one(t) for t in texts]

    embed_queries = embed


class OnnxEmbedder:
    """Local, CPU, no network, no API key: BAAI bge-small-en-v1.5 (int8 ONNX, 384 dimensions, CLS pooling, L2-normalised)
    run with the onnxruntime already used for the VAD. Chosen as the default real provider because it is 384-wide
    natively (no schema change), costs nothing, adds ~10 ms instead of a network round trip to every voice turn, and
    keeps visitor questions on our own server. English-only: see the README for the multilingual option."""
    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
    MAX_TOKENS = 512

    def __init__(self, model_dir: str, dim: int = 384, batch_size: int = 16, threads: int = 2) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer
        d = Path(model_dir)
        if not (d / "model.onnx").exists() or not (d / "tokenizer.json").exists():
            raise FileNotFoundError(f"embedding model not found in {d} (run scripts/download_embedding_model.py)")
        self.dim, self.batch_size = dim, batch_size
        self.model_id = "bge-small-en-v1.5-int8"
        self._tok = Tokenizer.from_file(str(d / "tokenizer.json"))
        self._tok.enable_truncation(max_length=self.MAX_TOKENS)
        self._tok.enable_padding()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self._sess = ort.InferenceSession(str(d / "model.onnx"), opts, providers=["CPUExecutionProvider"])
        self._inputs = {i.name for i in self._sess.get_inputs()}

    def _encode(self, texts: list[str]) -> list[list[float]]:
        import numpy as np
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            enc = self._tok.encode_batch(texts[i:i + self.batch_size])
            feed = {"input_ids": np.array([e.ids for e in enc], dtype=np.int64),
                    "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64)}
            if "token_type_ids" in self._inputs:
                feed["token_type_ids"] = np.zeros_like(feed["input_ids"])
            hidden = self._sess.run(None, feed)[0]            # [batch, tokens, dim]
            cls = hidden[:, 0, :]                              # bge uses the [CLS] vector
            cls = cls / np.maximum(np.linalg.norm(cls, axis=1, keepdims=True), 1e-12)
            if cls.shape[1] != self.dim:
                raise ValueError(f"model produced {cls.shape[1]} dimensions, expected {self.dim}")
            out.extend(cls.astype(float).tolist())
        return out

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return await asyncio.to_thread(self._encode, texts)  # inference never blocks the event loop

    async def embed_queries(self, texts: list[str]) -> list[list[float]]:
        return await asyncio.to_thread(self._encode, [self.QUERY_PREFIX + t for t in texts])


class OpenAICompatEmbedder:
    """Any service speaking POST {base_url}/embeddings (OpenAI, Voyage-compatible gateways, local servers).
    Not verified against a live service in this repository: covered by a mocked-transport test only."""

    RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}

    def __init__(self, base_url: str, api_key: str, model: str, dim: int = 384, timeout_s: float = 10.0,
                 transport: httpx.AsyncBaseTransport | None = None, max_retries: int = 3, backoff_s: float = 0.5) -> None:
        self.dim, self.model, self.max_retries, self.backoff_s = dim, model, max_retries, backoff_s
        self.model_id = f"openai:{model}:{dim}"
        self._client = httpx.AsyncClient(base_url=base_url.rstrip("/"), timeout=timeout_s, transport=transport,
                                         headers={"Authorization": f"Bearer {api_key}"})

    async def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), 64):
            r = await self._post({"model": self.model, "input": texts[i:i + 64], "dimensions": self.dim})
            rows = sorted(r.json()["data"], key=lambda d: d["index"])
            for d in rows:
                if len(d["embedding"]) != self.dim:
                    raise ValueError(f"embedding has {len(d['embedding'])} dimensions, expected {self.dim}")
                out.append(d["embedding"])
        return out


    embed_queries = embed

    async def _post(self, body: dict):
        """Retries rate limits, 5xx and network errors with exponential backoff (honouring Retry-After); other 4xx fail at once."""
        for attempt in range(self.max_retries + 1):
            try:
                r = await self._client.post("/embeddings", json=body)
                if r.status_code not in self.RETRY_STATUS:
                    r.raise_for_status()
                    return r
                delay = float(r.headers.get("retry-after", 0) or 0)
                err: Exception = RuntimeError(f"embedding service returned HTTP {r.status_code}")
            except (httpx.TransportError, httpx.TimeoutException) as e:
                delay, err = 0.0, e
            if attempt == self.max_retries:
                raise err
            await asyncio.sleep(max(delay, self.backoff_s * 2 ** attempt))


class EmbeddingConfigError(RuntimeError):
    """The embedding provider is not (correctly) configured. The message names what is missing; it never contains a credential."""


class EmbeddingDimensionError(EmbeddingConfigError):
    """The service returned vectors of a different width than EMBEDDING_DIM."""


class EmbeddingServiceError(RuntimeError):
    """The hosted service failed (retries exhausted, rejected request or malformed response)."""


class UnavailableEmbedder:
    """Stands in when the configured provider cannot be built (missing token / endpoint). The app keeps running with full-text search
    only; every embedding call raises the configuration error. It NEVER falls back to a local model."""

    def __init__(self, dim: int, reason: str) -> None:
        self.dim, self.reason, self.model_id = dim, reason, "unconfigured"

    async def embed(self, texts: list[str]) -> list[list[float]]:
        raise EmbeddingConfigError(self.reason)

    embed_queries = embed


class HuggingFaceEmbedder:
    """BAAI/bge-m3 (or any feature-extraction model) through Hugging Face HOSTED inference: nothing is downloaded and no model runs locally.
    Two supported routes, chosen by configuration and never guessed:
      * a dedicated Inference Endpoint  -> HF_EMBEDDING_ENDPOINT_URL (preferred for production)
      * an Inference Provider           -> HF_EMBEDDING_PROVIDER (for example deepinfra or parasail: the providers that list bge-m3 as feature-extraction)
    Documents and queries use the same model with no instruction prefix (BGE-M3 needs none). Dense vectors only, L2-normalised here so cosine
    distance in pgvector is well defined whatever the service does. Requests are batched, run with bounded concurrency, time out, and retry
    transient failures (429, 5xx, timeouts, connection errors) with exponential backoff, honouring Retry-After. The width of every response is
    checked against EMBEDDING_DIM. The token is never logged or included in an error."""
    TRANSIENT = {408, 409, 425, 429, 500, 502, 503, 504}

    def __init__(self, token: str, model: str = "BAAI/bge-m3", dim: int = 1024, *, endpoint_url: str = "", provider: str = "", batch_size: int = 32,
                 concurrency: int = 4, timeout_s: float = 30.0, max_retries: int = 5, backoff_s: float = 1.0, max_backoff_s: float = 30.0,
                 client=None, sleep=None) -> None:
        missing = [n for n, v in (("HF_TOKEN", token), ("HF_EMBEDDING_ENDPOINT_URL (dedicated endpoint) or HF_EMBEDDING_PROVIDER (Inference Providers)", endpoint_url or provider)) if not v]
        if client is None and missing:
            raise EmbeddingConfigError("Hugging Face embeddings are not configured: missing " + "; ".join(missing))
        self.model, self.dim, self.endpoint = model, dim, bool(endpoint_url)
        self.model_id = f"hf:{model}:{dim}"
        self.batch_size, self.concurrency, self.timeout_s = max(1, batch_size), max(1, concurrency), timeout_s
        self.max_retries, self.backoff_s, self.max_backoff_s = max_retries, backoff_s, max_backoff_s
        self._sleep = sleep or asyncio.sleep
        if client is None:
            from huggingface_hub import AsyncInferenceClient  # imported lazily: only the hosted client, never a model
            client = (AsyncInferenceClient(model=endpoint_url, token=token, timeout=timeout_s) if endpoint_url
                      else AsyncInferenceClient(provider=provider, token=token, timeout=timeout_s))
        self._client = client
        self._model_arg = None if endpoint_url else model  # an endpoint serves exactly one model; a provider needs the model id
        self.reset_stats()

    # ---- statistics (for the indexing report and the benchmark) ----
    def reset_stats(self) -> None:
        self._lat: list[float] = []
        self.requests = self.retries = self.failures = self.texts = 0
        self._t0 = time.monotonic()

    def stats(self) -> dict:
        lat = sorted(self._lat)
        p95 = lat[min(len(lat) - 1, max(0, int(round(0.95 * len(lat))) - 1))] if lat else None
        elapsed = time.monotonic() - self._t0
        return {"requests": self.requests, "retries": self.retries, "failures": self.failures, "texts": self.texts, "elapsed_s": round(elapsed, 2),
                "texts_per_second": round(self.texts / elapsed, 1) if elapsed and self.texts else None,
                "request_ms_avg": round(sum(lat) / len(lat) * 1000, 1) if lat else None, "request_ms_p95": round(p95 * 1000, 1) if p95 is not None else None,
                "request_ms_max": round(lat[-1] * 1000, 1) if lat else None}

    # ---- one request, with retries ----
    @staticmethod
    def _status(e: BaseException) -> int | None:
        return getattr(getattr(e, "response", None), "status_code", None) or getattr(e, "status_code", None)

    async def _request(self, batch: list[str]) -> list[list[float]]:
        import numpy as np
        for attempt in range(self.max_retries + 1):
            t0 = time.monotonic()
            retry_after = 0.0
            try:
                self.requests += 1
                raw = await asyncio.wait_for(self._client.feature_extraction(batch, model=self._model_arg), self.timeout_s + 5)
                self._lat.append(time.monotonic() - t0)
                arr = np.asarray(raw, dtype=np.float64)
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001  classified below; the original (which may echo request details) is never re-raised
                self._lat.append(time.monotonic() - t0)
                status, kind = self._status(e), type(e).__name__
                if status in (401, 403):
                    self.failures += 1
                    raise EmbeddingConfigError(f"Hugging Face rejected the credentials (HTTP {status}): check HF_TOKEN and that it may call this model/endpoint") from None
                if status == 404:
                    self.failures += 1
                    raise EmbeddingConfigError("Hugging Face returned 404: check HF_EMBEDDING_ENDPOINT_URL / HF_EMBEDDING_MODEL / HF_EMBEDDING_PROVIDER") from None
                # a known HTTP status decides on its own (HfHubHTTPError subclasses OSError, so a 400 must not look like a network error)
                transient = (status in self.TRANSIENT) if status is not None else (isinstance(e, (TimeoutError, OSError)) or "Timeout" in kind or "Transport" in kind or "Connect" in kind)
                if not transient:
                    self.failures += 1
                    log.error("hf_embedding_rejected", extra={"status": status, "error": kind})
                    raise EmbeddingServiceError(f"Hugging Face rejected the request (HTTP {status}, {kind})") from None
                if attempt == self.max_retries:
                    self.failures += 1
                    log.error("hf_embedding_gave_up", extra={"status": status, "error": kind, "attempts": attempt + 1})
                    raise EmbeddingServiceError(f"Hugging Face embedding failed after {attempt + 1} attempts ({status or kind})") from None
                hdr = getattr(getattr(e, "response", None), "headers", None) or {}
                try:
                    retry_after = float(hdr.get("retry-after", 0) or 0)
                except (TypeError, ValueError):
                    retry_after = 0.0
                self.retries += 1
                delay = max(retry_after, min(self.max_backoff_s, self.backoff_s * 2 ** attempt))
                log.warning("hf_embedding_retry", extra={"status": status, "error": kind, "attempt": attempt + 1, "delay_s": round(delay, 2)})
                await self._sleep(delay)
                continue
            return self._validated(arr, len(batch))
        raise AssertionError("unreachable")

    def _validated(self, arr, n: int) -> list[list[float]]:
        import numpy as np
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2:
            self.failures += 1
            raise EmbeddingServiceError(f"unexpected response shape {tuple(arr.shape)}: expected one pooled vector per text (token-level output? use a pooled feature-extraction endpoint)")
        if arr.shape[0] != n:
            self.failures += 1
            raise EmbeddingServiceError(f"service returned {arr.shape[0]} vectors for {n} texts")
        if arr.shape[1] != self.dim:
            self.failures += 1
            raise EmbeddingDimensionError(f"{self.model} returned {arr.shape[1]}-dimensional vectors but EMBEDDING_DIM is {self.dim}")
        if not np.isfinite(arr).all():
            self.failures += 1
            raise EmbeddingServiceError("service returned non-finite values")
        norms = np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-12)
        return (arr / norms).tolist()

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        clean = [t if t.strip() else " " for t in texts]  # services reject empty strings
        batches = [clean[i:i + self.batch_size] for i in range(0, len(clean), self.batch_size)]
        sem = asyncio.Semaphore(self.concurrency)
        out: list[list[list[float]]] = [[] for _ in batches]

        async def run(i: int) -> None:
            async with sem:
                out[i] = await self._request(batches[i])
        try:
            async with asyncio.TaskGroup() as tg:  # one failure cancels the batches still in flight
                for i in range(len(batches)):
                    tg.create_task(run(i))
        except ExceptionGroup as eg:  # callers see the real error type, configuration problems first
            errs = sorted(eg.exceptions, key=lambda x: not isinstance(x, EmbeddingConfigError))
            raise errs[0] from None
        self.texts += len(texts)
        return [v for part in out for v in part]

    embed_queries = embed  # BGE-M3 uses no query instruction: queries and documents are embedded identically

    async def probe(self) -> int:
        """One real request: returns the width the service actually produces (raises EmbeddingDimensionError if it is not EMBEDDING_DIM)."""
        return len((await self.embed(["dimension probe"]))[0])


class CloudflareEmbedder(HuggingFaceEmbedder):
    """BAAI/bge-m3 through Cloudflare Workers AI (hosted; nothing runs locally):
    POST https://api.cloudflare.com/client/v4/accounts/{account}/ai/run/{model}  with {"text": [...]}  ->  {"result": {"shape": [n, d], "data": [[...]]}, "success": true}.
    Reuses the batching, bounded concurrency, statistics, width validation (the width is read from the response, never assumed) and L2 normalisation
    of the hosted client; only the transport differs. Retries only retryable failures (408/409/425/429/5xx, timeouts, connection errors), honouring
    Retry-After. 401/403/404 are configuration errors. The API token is sent only in the Authorization header and never logged or put in an error."""
    API = "https://api.cloudflare.com/client/v4"

    def __init__(self, account_id: str, api_token: str, model: str = "@cf/baai/bge-m3", dim: int = 1024, *, batch_size: int = 32, concurrency: int = 4,
                 timeout_s: float = 30.0, max_retries: int = 5, backoff_s: float = 1.0, max_backoff_s: float = 30.0, transport=None, sleep=None) -> None:
        missing = [n for n, v in (("CLOUDFLARE_ACCOUNT_ID", account_id), ("CLOUDFLARE_API_TOKEN", api_token), ("CLOUDFLARE_EMBEDDING_MODEL", model)) if not v]
        if transport is None and missing:
            raise EmbeddingConfigError("Cloudflare embeddings are not configured: missing " + ", ".join(missing))
        self.model, self.dim, self.endpoint = model, dim, False
        self.model_id = f"cf:{model}:{dim}"
        self.batch_size, self.concurrency, self.timeout_s = max(1, batch_size), max(1, concurrency), timeout_s
        self.max_retries, self.backoff_s, self.max_backoff_s = max_retries, backoff_s, max_backoff_s
        self._sleep = sleep or asyncio.sleep
        self._url = f"{self.API}/accounts/{account_id}/ai/run/{model}"
        self._client = httpx.AsyncClient(timeout=timeout_s, headers={"Authorization": f"Bearer {api_token}"}, transport=transport)
        self.reset_stats()

    @staticmethod
    def _parse(resp) -> "object":
        import numpy as np
        try:
            body = resp.json()
        except ValueError:
            raise EmbeddingServiceError("Cloudflare returned a non-JSON response") from None
        if not isinstance(body, dict) or not body.get("success", False):
            errs = body.get("errors") if isinstance(body, dict) else None
            msg = "; ".join(str(e.get("message", "")) for e in errs if isinstance(e, dict))[:300] if isinstance(errs, list) else ""
            raise EmbeddingServiceError(f"Cloudflare reported failure: {msg or 'no error detail'}")
        data = (body.get("result") or {}).get("data")
        if not isinstance(data, list) or not data:
            raise EmbeddingServiceError("Cloudflare response has no result.data vectors")
        try:
            return np.asarray(data, dtype=np.float64)
        except (TypeError, ValueError):
            raise EmbeddingServiceError("Cloudflare returned ragged or non-numeric vectors") from None

    async def _request(self, batch: list[str]) -> list[list[float]]:
        for attempt in range(self.max_retries + 1):
            t0 = time.monotonic()
            retry_after, status, kind = 0.0, None, ""
            try:
                self.requests += 1
                resp = await self._client.post(self._url, json={"text": batch})
                self._lat.append(time.monotonic() - t0)
                status = resp.status_code
                if status < 400:
                    return self._validated(self._parse(resp), len(batch))
                hdr = resp.headers
                try:
                    retry_after = float(hdr.get("retry-after", 0) or 0)
                except (TypeError, ValueError):
                    retry_after = 0.0
                kind = "HTTPStatus"
            except asyncio.CancelledError:
                raise
            except (EmbeddingServiceError, EmbeddingConfigError):
                raise
            except Exception as e:  # noqa: BLE001  network-level failure; the original (which may echo the URL) is never re-raised
                self._lat.append(time.monotonic() - t0)
                kind = type(e).__name__
                if not (isinstance(e, (TimeoutError, OSError)) or "Timeout" in kind or "Transport" in kind or "Connect" in kind or "Read" in kind or "Network" in kind):
                    self.failures += 1
                    raise EmbeddingServiceError(f"Cloudflare request failed ({kind})") from None
            if status in (401, 403):
                self.failures += 1
                raise EmbeddingConfigError(f"Cloudflare rejected the credentials (HTTP {status}): check CLOUDFLARE_API_TOKEN (needs Workers AI permission) and CLOUDFLARE_ACCOUNT_ID")
            if status == 404:
                self.failures += 1
                raise EmbeddingConfigError("Cloudflare returned 404: check CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_EMBEDDING_MODEL")
            if status is not None and status not in self.TRANSIENT:
                self.failures += 1
                log.error("cf_embedding_rejected", extra={"status": status})
                raise EmbeddingServiceError(f"Cloudflare rejected the request (HTTP {status})")
            if attempt == self.max_retries:
                self.failures += 1
                log.error("cf_embedding_gave_up", extra={"status": status, "error": kind, "attempts": attempt + 1})
                raise EmbeddingServiceError(f"Cloudflare embedding failed after {attempt + 1} attempts ({status or kind})")
            self.retries += 1
            delay = max(retry_after, min(self.max_backoff_s, self.backoff_s * 2 ** attempt))
            log.warning("cf_embedding_retry", extra={"status": status, "error": kind, "attempt": attempt + 1, "delay_s": round(delay, 2)})
            await self._sleep(delay)
        raise AssertionError("unreachable")


def vec_literal(v: list[float]) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in v) + "]"


def make_embedder(settings) -> Embedder:
    if settings.embedding_provider == "cloudflare":
        return CloudflareEmbedder(
            settings.cloudflare_account_id, settings.cloudflare_api_token.get_secret_value(), settings.cloudflare_embedding_model, settings.embedding_dim,
            batch_size=settings.cf_batch_size, concurrency=settings.cf_concurrency, timeout_s=settings.cf_timeout_s,
            max_retries=settings.cf_max_retries, backoff_s=settings.cf_backoff_s)
    if settings.embedding_provider == "huggingface":
        return HuggingFaceEmbedder(
            settings.hf_token.get_secret_value(), settings.hf_embedding_model, settings.embedding_dim, endpoint_url=settings.hf_embedding_endpoint_url,
            provider=settings.hf_embedding_provider, batch_size=settings.hf_batch_size, concurrency=settings.hf_concurrency, timeout_s=settings.hf_timeout_s,
            max_retries=settings.hf_max_retries, backoff_s=settings.hf_backoff_s)
    if settings.embedding_provider == "onnx":
        return OnnxEmbedder(settings.embedding_model_dir, settings.embedding_dim)
    if settings.embedding_provider == "openai":
        return OpenAICompatEmbedder(settings.embedding_api_url, settings.embedding_api_key.get_secret_value(),
                                    settings.embedding_model, settings.embedding_dim)
    return HashEmbedder(settings.embedding_dim)
