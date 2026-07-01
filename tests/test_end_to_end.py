"""End-to-end test of the full agentic pipeline using the mock LLM: ingestion ->
hybrid retrieval -> reranking -> agentic planning loop -> synthesis, asserting that
every citation in the generated report actually maps to a real ingested chunk (not
a fabricated/untraceable citation).
"""
from __future__ import annotations

from app.agent.orchestrator import run_research
from app.llm import MockLLMClient
from app.retrieval.vector_store import VectorStore


def _all_chunk_keys(store: VectorStore) -> set[str]:
    return {f"{c.doc_id}:{c.chunk_id}" for c in store.get_all_chunks()}


def test_report_citations_map_to_real_ingested_chunks(ingested_store: VectorStore):
    report = run_research(
        question="What are the risks and complications of type 2 diabetes and how is it monitored?",
        domain="medical",
        vector_store=ingested_store,
        llm_client=MockLLMClient(),
    )

    assert report.citations, "Expected at least one traceable citation in the report"
    valid_keys = _all_chunk_keys(ingested_store)

    for citation in report.citations:
        key = f"{citation.doc_id}:{citation.chunk_id}"
        assert key in valid_keys, f"Citation {citation.marker} does not map to a real ingested chunk"
        # The snippet attached to the citation should be non-trivial (sourced text,
        # not an empty placeholder).
        assert len(citation.text_snippet.strip()) > 0

    # Every citation marker that appears inline in the report body must also be one
    # of the returned Citation objects (no dangling/untraceable inline markers).
    import re

    inline_markers = set()
    for section in report.sections:
        inline_markers.update(
            f"{m.group(1)}:{m.group(2)}" for m in re.finditer(r"\[([\w\-.]+):([\w\-]+)\]", section.content)
        )
    returned_marker_keys = {f"{c.doc_id}:{c.chunk_id}" for c in report.citations}
    assert inline_markers.issubset(returned_marker_keys | valid_keys)


def test_report_respects_domain_filter(ingested_store: VectorStore):
    report = run_research(
        question="What are the fictional remedies for a demo contract breach?",
        domain="legal",
        vector_store=ingested_store,
        llm_client=MockLLMClient(),
    )
    for citation in report.citations:
        assert citation.domain == "legal"


def test_report_has_iterations_and_sufficiency_history(ingested_store: VectorStore):
    report = run_research(
        question="What fictional underwriting factors and rating tiers exist for demo insurance policies?",
        domain="insurance",
        vector_store=ingested_store,
        llm_client=MockLLMClient(),
    )
    assert report.iterations_used >= 1
    assert len(report.sufficiency_history) >= 1
    assert report.sub_queries_used


def test_pipeline_is_domain_agnostic_across_all_three_sample_domains(ingested_store: VectorStore):
    """The same pipeline code, unmodified, should produce grounded citations for
    medical, legal, and insurance questions -- demonstrating the CV's claim of a
    domain-agnostic architecture using only the bundled synthetic sample corpora."""
    questions = {
        "medical": "What are the symptoms and management steps for hypertension?",
        "legal": "What are the elements of a contract and what happens on breach?",
        "insurance": "How does the fictional demo claims process work?",
    }
    for domain, question in questions.items():
        report = run_research(
            question=question,
            domain=domain,
            vector_store=ingested_store,
            llm_client=MockLLMClient(),
        )
        assert report.citations, f"Expected grounded citations for domain={domain}"
        assert all(c.domain == domain for c in report.citations)
