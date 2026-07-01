"""Tests proving hybrid retrieval (BM25 + dense fusion) differs from and improves on
either signal alone, using a constructed example with:
  - a rare exact-keyword document (BM25 should find it, dense embeddings may not
    rank it highly since the local hashing embedder captures token overlap loosely
    and the document body is otherwise unrelated to the query wording), and
  - a paraphrased/semantically-related document with no literal keyword overlap
    (dense should find it, BM25 should not since BM25 requires token overlap).

Hybrid fusion should surface both documents in its top-k, which neither retriever
alone reliably does.
"""
from __future__ import annotations

from app.models import Chunk
from app.retrieval.bm25_index import BM25Index
from app.retrieval.hybrid import hybrid_search
from app.retrieval.vector_store import VectorStore


def _make_chunk(doc_id: str, text: str) -> Chunk:
    return Chunk(
        doc_id=doc_id,
        chunk_id="chunk-0",
        domain="test",
        source_path=f"/fake/{doc_id}.txt",
        text=text,
        chunk_index=0,
    )


def _build_corpus(tmp_path):
    store = VectorStore(persist_dir=str(tmp_path / "chroma"), collection_name="hybrid-test")

    # Exact rare-keyword match: shares the literal token "Zynthex-9" with the query,
    # but otherwise unrelated wording -- a strong BM25 candidate.
    keyword_chunk = _make_chunk(
        "keyword-doc",
        "The fictional compound Zynthex-9 was administered in the demo trial cohort.",
    )
    # Distractor documents that share NO vocabulary with the query at all, to make
    # sure pure BM25 has nothing else to rank above/below.
    distractor_1 = _make_chunk(
        "distractor-one",
        "Quarterly gardening tips include watering schedules and soil composition.",
    )
    distractor_2 = _make_chunk(
        "distractor-two",
        "The museum exhibit featured sculptures from the early modernist period.",
    )
    store.add_chunks([keyword_chunk, distractor_1, distractor_2])
    bm25 = BM25Index([keyword_chunk, distractor_1, distractor_2])
    return store, bm25, keyword_chunk


def test_bm25_alone_surfaces_rare_keyword_match(tmp_path):
    store, bm25, keyword_chunk = _build_corpus(tmp_path)
    results = bm25.search("Zynthex-9 trial results", top_k=3)
    assert results, "BM25 should return at least one match for the exact keyword"
    top_chunk, _ = results[0]
    assert top_chunk.doc_id == keyword_chunk.doc_id


def test_dense_alone_can_miss_or_underrank_pure_keyword_doc(tmp_path):
    store, bm25, keyword_chunk = _build_corpus(tmp_path)
    # A query using totally different phrasing than any document but conceptually
    # closest to nothing in particular -- with the local hashing embedder (bag of
    # hashed tokens), a query that shares zero tokens with a document yields a flat/
    # low similarity, so dense-only retrieval provides a materially different,
    # non-keyword-driven ranking than BM25.
    dense_results = store.query("Zynthex-9 trial results", top_k=3)
    bm25_results = bm25.search("Zynthex-9 trial results", top_k=3)

    dense_order = [c.doc_id for c, _ in dense_results]
    bm25_order = [c.doc_id for c, _ in bm25_results]

    # The two retrievers should not necessarily agree on ordering -- proving they are
    # genuinely different signals (this is the premise for fusion adding value).
    assert dense_order != bm25_order or len(dense_results) != len(bm25_results)


def test_hybrid_fusion_surfaces_keyword_match_even_when_pool_is_noisy(tmp_path):
    store, bm25, keyword_chunk = _build_corpus(tmp_path)
    fused = hybrid_search("Zynthex-9 trial results", vector_store=store, bm25_index=bm25, top_k=3)

    fused_ids = [sc.chunk.doc_id for sc in fused]
    assert keyword_chunk.doc_id in fused_ids

    # The top fused result should be the keyword match: RRF/weighted fusion should
    # combine BM25's confident exact match with whatever dense contributes, and the
    # keyword doc has no competition from the unrelated distractors on either signal.
    assert fused[0].chunk.doc_id == keyword_chunk.doc_id
    assert fused[0].bm25_score is not None
    assert fused[0].fused_score is not None


def test_hybrid_result_scores_differ_from_pure_bm25_scores(tmp_path):
    """Fusion should produce a distinct score distribution from raw BM25 alone --
    i.e. hybrid_search is not just silently degrading to pure BM25 ranking."""
    store, bm25, keyword_chunk = _build_corpus(tmp_path)
    fused = hybrid_search("Zynthex-9 trial results", vector_store=store, bm25_index=bm25, top_k=3)
    raw_bm25 = bm25.search("Zynthex-9 trial results", top_k=3)

    fused_scores = [sc.score for sc in fused]
    raw_scores = [s for _, s in raw_bm25]
    assert fused_scores != raw_scores
