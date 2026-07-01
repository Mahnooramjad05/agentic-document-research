"""Hybrid retrieval: fuse BM25 (sparse/keyword) and dense (embedding) search results.

Two fusion strategies are supported (see Settings.fusion_method):
  - "rrf": Reciprocal Rank Fusion. score = sum(1 / (k + rank)) across the retriever
    lists a chunk appears in. Rank-based, so it is insensitive to the very different
    numeric scales of BM25 scores vs. cosine similarities -- generally the more
    robust default and used by default here.
  - "weighted": Weighted score fusion after min-max normalizing each retriever's
    scores to [0, 1], combined as bm25_weight * norm_bm25 + dense_weight * norm_dense.

Either way, the result is a single fused ranking that is then handed to the reranker.
"""
from __future__ import annotations

from app.config import settings
from app.models import Chunk, ScoredChunk
from app.retrieval.bm25_index import BM25Index
from app.retrieval.vector_store import VectorStore


def _normalize(scores: list[float]) -> list[float]:
    if not scores:
        return []
    lo, hi = min(scores), max(scores)
    if hi - lo < 1e-12:
        return [1.0 for _ in scores]
    return [(s - lo) / (hi - lo) for s in scores]


def hybrid_search(
    query: str,
    vector_store: VectorStore,
    bm25_index: BM25Index,
    top_k: int | None = None,
    domain: str | None = None,
    fusion_method: str | None = None,
) -> list[ScoredChunk]:
    """Run BM25 + dense search and fuse the results into a single ranked list."""
    top_k = top_k or settings.hybrid_top_k
    fusion_method = (fusion_method or settings.fusion_method).strip().lower()

    # Retrieve a slightly larger candidate pool from each retriever than the final
    # top_k so fusion has enough material to work with.
    pool_size = max(top_k * 3, top_k + 5)

    dense_results = vector_store.query(query, top_k=pool_size, domain=domain)
    bm25_results = bm25_index.search(query, top_k=pool_size)

    if domain:
        bm25_results = [(c, s) for c, s in bm25_results if c.domain == domain]

    by_key: dict[str, ScoredChunk] = {}

    def key_of(chunk: Chunk) -> str:
        return f"{chunk.doc_id}::{chunk.chunk_id}"

    if fusion_method == "weighted":
        dense_norm = _normalize([s for _, s in dense_results])
        bm25_norm = _normalize([s for _, s in bm25_results])
        for (chunk, raw_score), norm_score in zip(dense_results, dense_norm):
            k = key_of(chunk)
            by_key[k] = ScoredChunk(chunk=chunk, score=0.0, dense_score=raw_score)
            by_key[k].fused_score = settings.dense_weight * norm_score
        for (chunk, raw_score), norm_score in zip(bm25_results, bm25_norm):
            k = key_of(chunk)
            weighted = settings.bm25_weight * norm_score
            if k in by_key:
                by_key[k].bm25_score = raw_score
                by_key[k].fused_score = (by_key[k].fused_score or 0.0) + weighted
            else:
                by_key[k] = ScoredChunk(chunk=chunk, score=0.0, bm25_score=raw_score, fused_score=weighted)
    else:  # reciprocal rank fusion (default)
        rrf_k = settings.rrf_k
        for rank, (chunk, raw_score) in enumerate(dense_results):
            k = key_of(chunk)
            contrib = 1.0 / (rrf_k + rank + 1)
            if k not in by_key:
                by_key[k] = ScoredChunk(chunk=chunk, score=0.0, dense_score=raw_score, fused_score=0.0)
            else:
                by_key[k].dense_score = raw_score
            by_key[k].fused_score = (by_key[k].fused_score or 0.0) + contrib
        for rank, (chunk, raw_score) in enumerate(bm25_results):
            k = key_of(chunk)
            contrib = 1.0 / (rrf_k + rank + 1)
            if k not in by_key:
                by_key[k] = ScoredChunk(chunk=chunk, score=0.0, bm25_score=raw_score, fused_score=0.0)
            else:
                by_key[k].bm25_score = raw_score
            by_key[k].fused_score = (by_key[k].fused_score or 0.0) + contrib

    for scored in by_key.values():
        scored.score = scored.fused_score or 0.0

    ranked = sorted(by_key.values(), key=lambda sc: sc.score, reverse=True)
    return ranked[:top_k]
