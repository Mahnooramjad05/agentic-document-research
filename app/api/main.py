"""FastAPI application exposing the agentic research pipeline.

Endpoints:
  POST /research  - run the agentic research loop for a question (+ optional domain
                     filter) and return a structured, source-grounded report.
  GET  /health     - basic liveness/readiness info, including vector store size and
                     which LLM/embedding providers are active.

The vector store is opened once at startup (module-level singleton) so repeated
requests reuse the same on-disk Chroma collection rather than reopening it per call.
"""
from __future__ import annotations

from fastapi import FastAPI, HTTPException

from app.agent.orchestrator import run_research
from app.api.schemas import HealthResponse, ResearchRequest, ResearchResponse
from app.config import settings
from app.llm import get_llm_client
from app.retrieval.vector_store import VectorStore

app = FastAPI(
    title="Agentic Document Research & Report Generation",
    description=(
        "Domain-agnostic agentic RAG system combining hybrid retrieval, reranking, "
        "and an iterative LangGraph planning loop to produce source-grounded reports."
    ),
    version="0.1.0",
)

_vector_store: VectorStore | None = None


def get_vector_store() -> VectorStore:
    global _vector_store
    if _vector_store is None:
        _vector_store = VectorStore()
    return _vector_store


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    store = get_vector_store()
    return HealthResponse(
        status="ok",
        vector_store_documents=store.count(),
        llm_provider=settings.llm_provider,
        embedding_provider=settings.embedding_provider,
    )


@app.post("/research", response_model=ResearchResponse)
def research(request: ResearchRequest) -> ResearchResponse:
    store = get_vector_store()
    if store.count() == 0:
        raise HTTPException(
            status_code=400,
            detail=(
                "Vector store is empty. Run `python scripts/ingest.py` to ingest "
                "sample_docs/ (or your own documents) before calling /research."
            ),
        )
    llm_client = get_llm_client()
    report = run_research(
        question=request.question,
        domain=request.domain,
        vector_store=store,
        llm_client=llm_client,
        max_iterations=request.max_iterations,
    )
    return ResearchResponse(**report.model_dump())
