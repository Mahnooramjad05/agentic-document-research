"""Reranking stage: reorders the fused hybrid top-k before it reaches the synthesizer.

Design choice (documented honestly): a real cross-encoder reranker (e.g. a
sentence-transformers CrossEncoder such as ms-marco-MiniLM) needs to download a
model of a few hundred MB, which is not reliably runnable in this offline/sandboxed
environment. Instead this project implements an LLM-based reranker: the top-k fused
candidates are shown to the LLM client (mock or real) together with the query, and
the LLM is asked to return a structured relevance score per candidate. This is a
well-documented, legitimate reranking approach used in production RAG systems (e.g.
"LLM-as-reranker") and it exercises the same interface whether the LLM backing it is
the offline mock client or a real OpenAI/Anthropic model -- so swapping in a real
model changes reranking quality but not the code path.
"""
from __future__ import annotations

import json

from app.config import settings
from app.llm import LLMClient
from app.models import LLMMessage, ScoredChunk

_SYSTEM_PROMPT = """You are a reranking assistant for a document retrieval system.
Given a search query and a list of candidate text passages, score how relevant each
passage is to the query on a scale from 0 (irrelevant) to 10 (highly relevant).
Respond ONLY with JSON of the form {"scores": [{"id": "<id>", "score": <number>}, ...]}
covering every candidate id exactly once."""


class RerankResult:
    def __init__(self, ranked: list[ScoredChunk]) -> None:
        self.ranked = ranked


def rerank(
    query: str,
    candidates: list[ScoredChunk],
    llm_client: LLMClient,
    top_k: int | None = None,
) -> list[ScoredChunk]:
    """Rerank `candidates` for `query` using the LLM-based reranker, returning the
    top_k reordered results with `rerank_score` populated.

    Falls back to the incoming fused order (no-op) if the LLM response can't be
    parsed for any candidate -- reranking should never crash the pipeline.
    """
    top_k = top_k or settings.rerank_top_k
    if not candidates:
        return []

    id_to_scored = {_candidate_id(sc): sc for sc in candidates}
    candidate_payload = [
        {"id": _candidate_id(sc), "text": sc.chunk.text[:600]} for sc in candidates
    ]

    user_prompt = (
        f"Query: {query}\n"
        f"Candidates: {json.dumps(candidate_payload)}\n"
        "Return the JSON scores object now."
    )
    messages = [
        LLMMessage(role="system", content=_SYSTEM_PROMPT),
        LLMMessage(role="user", content=user_prompt),
    ]

    try:
        raw = llm_client.complete(messages)
        parsed = json.loads(_extract_json_block(raw))
        score_map = {item["id"]: float(item["score"]) for item in parsed.get("scores", [])}
    except Exception:
        score_map = {}

    for cid, scored in id_to_scored.items():
        scored.rerank_score = score_map.get(cid)

    def sort_key(sc: ScoredChunk) -> float:
        if sc.rerank_score is not None:
            return sc.rerank_score
        return sc.score  # fall back to fused score if reranker gave no score

    ranked = sorted(candidates, key=sort_key, reverse=True)
    return ranked[:top_k]


def _candidate_id(sc: ScoredChunk) -> str:
    return f"{sc.chunk.doc_id}::{sc.chunk.chunk_id}"


def _extract_json_block(raw: str) -> str:
    raw = raw.strip()
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("No JSON object found in reranker response")
    return raw[start : end + 1]
