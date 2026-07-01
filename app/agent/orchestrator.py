"""Top-level entry point: runs the agentic research graph and produces a
source-grounded ResearchReport.

This module is what the FastAPI layer (and tests) call. It is responsible for:
  1. Building/caching a BM25 index scoped to the requested domain.
  2. Running the compiled LangGraph research loop.
  3. Extracting only the citation markers that the synthesizer actually used AND
     that correspond to real chunks in the accumulated evidence -- so the API
     response never claims a citation that can't be traced back to a retrieved
     chunk.
"""
from __future__ import annotations

import re

from app.agent.graph import build_research_graph
from app.agent.state import ResearchState
from app.config import settings
from app.llm import LLMClient, get_llm_client
from app.models import Citation, ReportSection, ResearchReport, ScoredChunk
from app.retrieval.bm25_index import BM25Index
from app.retrieval.vector_store import VectorStore

_CITATION_RE = re.compile(r"\[([\w\-.]+):([\w\-]+)\]")


def run_research(
    question: str,
    domain: str | None = None,
    vector_store: VectorStore | None = None,
    llm_client: LLMClient | None = None,
    max_iterations: int | None = None,
) -> ResearchReport:
    store = vector_store or VectorStore()
    llm = llm_client or get_llm_client()
    max_iters = max_iterations if max_iterations is not None else settings.max_iterations

    all_chunks = store.get_all_chunks(domain=domain)
    bm25_index = BM25Index(all_chunks)

    def bm25_index_provider(requested_domain: str | None) -> BM25Index:
        if requested_domain == domain:
            return bm25_index
        return BM25Index(store.get_all_chunks(domain=requested_domain))

    graph = build_research_graph(store, llm, bm25_index_provider)

    initial_state: ResearchState = {
        "question": question,
        "domain": domain,
        "max_iterations": max_iters,
    }

    final_state = graph.invoke(initial_state, config={"recursion_limit": 50})

    evidence: list[ScoredChunk] = final_state.get("evidence") or []
    evidence_by_marker = {
        f"{sc.chunk.doc_id}:{sc.chunk.chunk_id}": sc for sc in evidence
    }

    raw_sections = final_state.get("report_sections") or []
    sections = [
        ReportSection(heading=s.get("heading", "Section"), content=s.get("content", ""))
        for s in raw_sections
    ]

    used_markers: set[str] = set()
    for section in sections:
        for match in _CITATION_RE.finditer(section.content):
            used_markers.add(f"{match.group(1)}:{match.group(2)}")

    citations: list[Citation] = []
    for marker in used_markers:
        scored = evidence_by_marker.get(marker)
        if scored is None:
            # The LLM cited something not actually present in the retrieved evidence.
            # Skip it rather than fabricate a traceable source -- citations in the
            # response must always map to a real ingested chunk.
            continue
        chunk = scored.chunk
        citations.append(
            Citation(
                marker=f"[{marker}]",
                doc_id=chunk.doc_id,
                chunk_id=chunk.chunk_id,
                domain=chunk.domain,
                source_path=chunk.source_path,
                text_snippet=chunk.text[:300],
            )
        )

    return ResearchReport(
        question=question,
        domain_filter=domain,
        sections=sections,
        citations=citations,
        iterations_used=final_state.get("iteration", 0),
        sub_queries_used=final_state.get("sub_queries") or [],
        sufficiency_history=final_state.get("sufficiency_history") or [],
    )
