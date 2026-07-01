"""Shared state object threaded through the LangGraph agentic research loop."""
from __future__ import annotations

from typing import TypedDict

from app.models import ScoredChunk, SufficiencyVerdict


class ResearchState(TypedDict, total=False):
    question: str
    domain: str | None
    iteration: int
    max_iterations: int
    sub_queries: list[str]
    pending_sub_queries: list[str]
    evidence: list[ScoredChunk]  # accumulated, deduplicated, reranked evidence
    sufficiency_history: list[SufficiencyVerdict]
    is_sufficient: bool
    report_sections: list[dict]
