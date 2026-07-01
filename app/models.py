"""Shared pydantic data models used across ingestion, retrieval, and the API."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Chunk(BaseModel):
    """A single retrievable unit of text produced by the ingestion pipeline."""

    doc_id: str
    chunk_id: str
    domain: str
    source_path: str
    text: str
    chunk_index: int

    @property
    def citation_key(self) -> str:
        """Stable citation marker, e.g. '[diabetes_overview:chunk_2]'."""
        return f"{self.doc_id}:{self.chunk_id}"


class ScoredChunk(BaseModel):
    """A chunk plus the score(s) that produced its rank at some pipeline stage."""

    chunk: Chunk
    score: float
    bm25_score: float | None = None
    dense_score: float | None = None
    fused_score: float | None = None
    rerank_score: float | None = None


class SubQuery(BaseModel):
    query: str
    rationale: str


class ResearchPlan(BaseModel):
    sub_queries: list[SubQuery]


class SufficiencyVerdict(BaseModel):
    """Structured output of the sufficiency check performed after each retrieval round."""

    sufficient: bool
    missing_aspects: list[str] = Field(default_factory=list)
    reasoning: str = ""


class Citation(BaseModel):
    marker: str  # e.g. "[diabetes_overview:chunk_2]"
    doc_id: str
    chunk_id: str
    domain: str
    source_path: str
    text_snippet: str


class ReportSection(BaseModel):
    heading: str
    content: str  # inline citation markers like [doc_id:chunk_id] embedded in the text


class ResearchReport(BaseModel):
    question: str
    domain_filter: str | None = None
    sections: list[ReportSection]
    citations: list[Citation]
    iterations_used: int
    sub_queries_used: list[str]
    sufficiency_history: list[SufficiencyVerdict]


class LLMMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str
