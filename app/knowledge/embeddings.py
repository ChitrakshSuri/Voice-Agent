"""Embedding providers. The provider is configurable (EMBEDDING_PROVIDER); the vector column is 384 wide,
so a real provider must be asked for 384 dimensions (EMBEDDING_DIM)."""
import asyncio
import hashlib
import math
import re
from pathlib import Path
from typing import Protocol

import httpx2 as httpx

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
            hidden = self._sess.run(None, feed)[0]            # [batch, tokens, 384]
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


def vec_literal(v: list[float]) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in v) + "]"


def make_embedder(settings) -> Embedder:
    if settings.embedding_provider == "onnx":
        return OnnxEmbedder(settings.embedding_model_dir, settings.embedding_dim)
    if settings.embedding_provider == "openai":
        return OpenAICompatEmbedder(settings.embedding_api_url, settings.embedding_api_key.get_secret_value(),
                                    settings.embedding_model, settings.embedding_dim)
    return HashEmbedder(settings.embedding_dim)
