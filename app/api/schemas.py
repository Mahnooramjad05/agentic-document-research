"""Request/response schemas for the FastAPI layer.

These wrap the internal pydantic models (app.models) to keep the public API contract
explicit and stable even if internal models evolve.
"""
from __future__ import annotations

from pydantic import BaseModel, Field

from app.models import Citation, ReportSection, SufficiencyVerdict


class ResearchRequest(BaseModel):
    question: str = Field(..., min_length=3, description="The research question to investigate.")
    domain: str | None = Field(
        default=None,
        description="Optional domain filter, e.g. 'medical', 'legal', or 'insurance'.",
    )
    max_iterations: int | None = Field(
        default=None, ge=1, le=10, description="Override the agentic loop's max iterations."
    )


class ResearchResponse(BaseModel):
    question: str
    domain_filter: str | None
    sections: list[ReportSection]
    citations: list[Citation]
    iterations_used: int
    sub_queries_used: list[str]
    sufficiency_history: list[SufficiencyVerdict]


class HealthResponse(BaseModel):
    status: str
    vector_store_documents: int
    llm_provider: str
    embedding_provider: str
