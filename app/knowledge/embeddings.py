"""Embedding providers. The provider is configurable (EMBEDDING_PROVIDER); the vector column is 384 wide,
so a real provider must be asked for 384 dimensions (EMBEDDING_DIM)."""
import hashlib
import math
import re
from typing import Protocol

import httpx2 as httpx

TOKEN = re.compile(r"[a-z0-9][a-z0-9+#.\-]*")


def tokens(text: str) -> list[str]:
    return [t.strip(".-") for t in TOKEN.findall(text.lower()) if t.strip(".-")]


class Embedder(Protocol):
    dim: int

    async def embed(self, texts: list[str]) -> list[list[float]]: ...


class HashEmbedder:
    """Deterministic, offline, free: hashed bag of words + bigrams (the 'hashing trick'). It captures word overlap,
    not meaning, so it is a baseline: hybrid retrieval leans on full-text search for exact terms. Use a real
    embedding model (EMBEDDING_PROVIDER=openai) for genuine semantic similarity."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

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


class OpenAICompatEmbedder:
    """Any service speaking POST {base_url}/embeddings (OpenAI, Voyage-compatible gateways, local servers).
    Not verified against a live service in this repository: covered by a mocked-transport test only."""

    def __init__(self, base_url: str, api_key: str, model: str, dim: int = 384, timeout_s: float = 10.0,
                 transport: httpx.AsyncBaseTransport | None = None) -> None:
        self.dim, self.model = dim, model
        self._client = httpx.AsyncClient(base_url=base_url.rstrip("/"), timeout=timeout_s, transport=transport,
                                         headers={"Authorization": f"Bearer {api_key}"})

    async def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), 64):
            r = await self._client.post("/embeddings", json={"model": self.model, "input": texts[i:i + 64], "dimensions": self.dim})
            r.raise_for_status()
            rows = sorted(r.json()["data"], key=lambda d: d["index"])
            for d in rows:
                if len(d["embedding"]) != self.dim:
                    raise ValueError(f"embedding has {len(d['embedding'])} dimensions, expected {self.dim}")
                out.append(d["embedding"])
        return out


def vec_literal(v: list[float]) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in v) + "]"


def make_embedder(settings) -> Embedder:
    if settings.embedding_provider == "openai":
        return OpenAICompatEmbedder(settings.embedding_api_url, settings.embedding_api_key.get_secret_value(),
                                    settings.embedding_model, settings.embedding_dim)
    return HashEmbedder(settings.embedding_dim)
