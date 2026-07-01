"""Pluggable embedding backends.

Design note (documented honestly): running a real sentence-transformer cross-encoder
or embedding model in this sandbox would require downloading multi-hundred-MB model
weights from the internet, which is unreliable in an offline/CI environment and heavy
for a demo repo. Instead, the default "local" embedder is a deterministic hashing
bag-of-words vectorizer (a simplified variant of the classic hashing-trick embedding):
each token is hashed into a fixed-size vector with sign flips, then L2-normalized. It
has no external dependencies, needs no download, and produces stable, comparable
vectors, which is exactly what's needed to demonstrate a real hybrid dense+sparse
retrieval pipeline end-to-end. It is obviously weaker than a trained neural embedding
model at capturing semantics/synonyms, and that tradeoff is called out in the README.

If an OpenAI API key is configured (EMBEDDING_PROVIDER=openai), a real
`text-embedding-3-small` embedding is used instead -- the interface is identical, so
swapping providers requires no code changes elsewhere.
"""
from __future__ import annotations

import hashlib
import re
from abc import ABC, abstractmethod

import numpy as np

from app.config import settings


class EmbeddingModel(ABC):
    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        ...

    def embed_one(self, text: str) -> list[float]:
        return self.embed([text])[0]


_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9\-]*")


class LocalHashingEmbedder(EmbeddingModel):
    """Deterministic, offline hashing-trick embedder. See module docstring."""

    def __init__(self, dim: int | None = None) -> None:
        self.dim = dim or settings.embedding_dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def _embed_one(self, text: str) -> list[float]:
        vec = np.zeros(self.dim, dtype=np.float64)
        tokens = _TOKEN_RE.findall(text.lower())
        if not tokens:
            return vec.tolist()
        for tok in tokens:
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[idx] += sign
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec.tolist()


class OpenAIEmbedder(EmbeddingModel):
    def __init__(self, model: str = "text-embedding-3-small") -> None:
        from openai import OpenAI  # local import so the package is optional

        if not settings.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is not set but EMBEDDING_PROVIDER=openai")
        self._client = OpenAI(api_key=settings.openai_api_key)
        self._model = model

    def embed(self, texts: list[str]) -> list[list[float]]:
        response = self._client.embeddings.create(model=self._model, input=texts)
        return [item.embedding for item in response.data]


def get_embedding_model(provider: str | None = None) -> EmbeddingModel:
    provider = (provider or settings.embedding_provider).strip().lower()
    if provider == "openai":
        return OpenAIEmbedder()
    return LocalHashingEmbedder()
