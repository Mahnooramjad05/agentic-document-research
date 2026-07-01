"""Sparse keyword retrieval using BM25 (rank_bm25)."""
from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

from app.models import Chunk

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9\-]*")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class BM25Index:
    """An in-memory BM25 index over a fixed set of chunks.

    Built fresh from whatever chunks are currently relevant (e.g. all chunks, or all
    chunks in a given domain) -- cheap enough to rebuild per-query for a demo-sized
    corpus, and it keeps the index trivially consistent with the vector store's
    contents without needing separate persistence/sync logic.
    """

    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self._tokenized = [tokenize(c.text) for c in chunks]
        self._bm25 = BM25Okapi(self._tokenized) if self._tokenized else None

    def search(self, query: str, top_k: int = 10) -> list[tuple[Chunk, float]]:
        if self._bm25 is None or not self.chunks:
            return []
        scores = self._bm25.get_scores(tokenize(query))
        ranked = sorted(zip(self.chunks, scores), key=lambda pair: pair[1], reverse=True)
        return [(chunk, float(score)) for chunk, score in ranked[:top_k] if score > 0]
