"""Tests for the sufficiency-check node: verifies that a deliberately incomplete
first retrieval round correctly triggers another iteration (insufficient verdict +
non-empty pending_sub_queries), while a rich, multi-source evidence set is accepted
as sufficient.
"""
from __future__ import annotations

from app.agent.nodes import make_sufficiency_node
from app.agent.state import ResearchState
from app.llm import MockLLMClient
from app.models import Chunk, ScoredChunk


def _scored_chunk(doc_id: str, chunk_id: str, text: str) -> ScoredChunk:
    chunk = Chunk(
        doc_id=doc_id,
        chunk_id=chunk_id,
        domain="test",
        source_path=f"/fake/{doc_id}.txt",
        text=text,
        chunk_index=0,
    )
    return ScoredChunk(chunk=chunk, score=1.0)


def test_insufficient_evidence_triggers_another_iteration():
    node = make_sufficiency_node(MockLLMClient())
    # Deliberately incomplete: only one source, and it barely mentions the question's
    # key terms, so keyword coverage will be low and distinct-source count will be < 2.
    state: ResearchState = {
        "question": "What are the risks and complications of type 2 diabetes and how is it monitored long-term?",
        "evidence": [_scored_chunk("diabetes-overview", "chunk-0", "Diabetes affects blood sugar.")],
        "iteration": 1,
        "max_iterations": 3,
        "sufficiency_history": [],
    }
    result = node(state)

    assert result["is_sufficient"] is False
    assert len(result["sufficiency_history"]) == 1
    verdict = result["sufficiency_history"][0]
    assert verdict.sufficient is False
    assert result["pending_sub_queries"], "Insufficient evidence must schedule follow-up sub-queries"


def test_sufficient_evidence_stops_the_loop():
    node = make_sufficiency_node(MockLLMClient())
    question = "What are the risk factors and management steps for hypertension?"
    rich_text_1 = (
        "Hypertension risk factors include high sodium intake, obesity, chronic stress, "
        "and smoking, per the synthetic demo notes."
    )
    rich_text_2 = (
        "Management steps for hypertension include reducing sodium intake, regular "
        "physical activity, medications, and routine blood pressure monitoring."
    )
    state: ResearchState = {
        "question": question,
        "evidence": [
            _scored_chunk("hypertension-overview", "chunk-0", rich_text_1),
            _scored_chunk("hypertension-overview", "chunk-1", rich_text_2),
        ],
        "iteration": 1,
        "max_iterations": 3,
        "sufficiency_history": [],
    }
    result = node(state)

    verdict = result["sufficiency_history"][0]
    assert verdict.sufficient is True
    assert result["is_sufficient"] is True
    assert result["pending_sub_queries"] == []


def test_max_iterations_forces_sufficiency_even_if_evidence_is_weak():
    node = make_sufficiency_node(MockLLMClient())
    state: ResearchState = {
        "question": "What are the risks and complications of type 2 diabetes?",
        "evidence": [_scored_chunk("diabetes-overview", "chunk-0", "Diabetes affects blood sugar.")],
        "iteration": 3,
        "max_iterations": 3,
        "sufficiency_history": [],
    }
    result = node(state)
    # Even though the underlying verdict would say insufficient, the loop must stop
    # once the iteration budget is exhausted so the graph always terminates.
    assert result["is_sufficient"] is True
