"""LangGraph node functions for the agentic research loop.

Flow (see app/agent/graph.py for the wiring):
  plan -> retrieve -> check_sufficiency -> (loop back to retrieve via refine, or
  proceed to synthesize) -> synthesize

Each node is a plain function: (ResearchState) -> partial ResearchState update, which
is how LangGraph merges node outputs back into the shared state.
"""
from __future__ import annotations

import json

from app.agent.state import ResearchState
from app.config import settings
from app.llm import LLMClient
from app.models import ResearchPlan, ScoredChunk, SufficiencyVerdict
from app.retrieval.bm25_index import BM25Index
from app.retrieval.hybrid import hybrid_search
from app.retrieval.reranker import rerank
from app.retrieval.vector_store import VectorStore

_PLANNER_SYSTEM = """You are a research planner for an agentic document research system.
Given a user's research question, break it down into a short list of focused
sub-queries that together would retrieve the evidence needed to answer it fully.
Respond ONLY with JSON: {"sub_queries": [{"query": "...", "rationale": "..."}, ...]}."""

_SUFFICIENCY_SYSTEM = """You are a sufficiency checker for an agentic research system.
Given the original question and the evidence gathered so far (source-tagged snippets),
decide whether the evidence is sufficient to write a complete, well-grounded answer.
Respond ONLY with JSON:
{"sufficient": true|false, "missing_aspects": ["..."], "reasoning": "..."}."""

_SYNTHESIS_SYSTEM = """You are a report synthesizer for an agentic research system.
Given the original question and the accumulated evidence (source-tagged snippets),
write a structured report. Every factual claim MUST include an inline citation marker
copied exactly from the evidence, in the form [doc_id:chunk_id]. Do not invent
citations that were not present in the evidence. Respond ONLY with JSON:
{"sections": [{"heading": "...", "content": "..."}, ...]}."""


def make_plan_node(llm_client: LLMClient):
    def plan_node(state: ResearchState) -> dict:
        question = state["question"]
        prompt = f"Question: {question}\nMax sub-queries: {settings.max_subqueries_per_plan}"
        from app.models import LLMMessage

        messages = [
            LLMMessage(role="system", content=_PLANNER_SYSTEM),
            LLMMessage(role="user", content=prompt),
        ]
        try:
            plan = llm_client.complete_json(messages, ResearchPlan)
            queries = [sq.query for sq in plan.sub_queries][: settings.max_subqueries_per_plan]
        except Exception:
            queries = [question]
        if not queries:
            queries = [question]
        return {
            "sub_queries": queries,
            "pending_sub_queries": list(queries),
            "iteration": 0,
            "evidence": [],
            "sufficiency_history": [],
        }

    return plan_node


def make_retrieve_node(vector_store: VectorStore, bm25_index_provider):
    """bm25_index_provider: callable(domain: str | None) -> BM25Index, so the index can
    be scoped to the current domain filter (or the whole corpus)."""

    def retrieve_node(state: ResearchState) -> dict:
        domain = state.get("domain")
        bm25_index: BM25Index = bm25_index_provider(domain)
        pending = state.get("pending_sub_queries") or [state["question"]]

        existing_evidence: list[ScoredChunk] = list(state.get("evidence") or [])
        seen_keys = {f"{sc.chunk.doc_id}::{sc.chunk.chunk_id}" for sc in existing_evidence}

        for sub_query in pending:
            fused = hybrid_search(
                sub_query,
                vector_store=vector_store,
                bm25_index=bm25_index,
                domain=domain,
            )
            for sc in fused:
                key = f"{sc.chunk.doc_id}::{sc.chunk.chunk_id}"
                if key not in seen_keys:
                    existing_evidence.append(sc)
                    seen_keys.add(key)

        return {
            "evidence": existing_evidence,
            "iteration": state.get("iteration", 0) + 1,
            "pending_sub_queries": [],
        }

    return retrieve_node


def make_rerank_node(llm_client: LLMClient):
    def rerank_node(state: ResearchState) -> dict:
        evidence = state.get("evidence") or []
        if not evidence:
            return {"evidence": evidence}
        reranked = rerank(state["question"], evidence, llm_client=llm_client)
        # Keep reranked evidence at the front, but retain any remaining candidates
        # (not in the reranked top-k) so later iterations still have them available
        # for context/sufficiency growth without losing history.
        reranked_keys = {f"{sc.chunk.doc_id}::{sc.chunk.chunk_id}" for sc in reranked}
        remainder = [
            sc for sc in evidence if f"{sc.chunk.doc_id}::{sc.chunk.chunk_id}" not in reranked_keys
        ]
        return {"evidence": reranked + remainder}

    return rerank_node


def make_sufficiency_node(llm_client: LLMClient):
    def sufficiency_node(state: ResearchState) -> dict:
        question = state["question"]
        evidence = state.get("evidence") or []
        evidence_block = _format_evidence(evidence)
        prompt = f"Question: {question}\nEvidence:\n{evidence_block}"
        from app.models import LLMMessage

        messages = [
            LLMMessage(role="system", content=_SUFFICIENCY_SYSTEM),
            LLMMessage(role="user", content=prompt),
        ]
        try:
            verdict = llm_client.complete_json(messages, SufficiencyVerdict)
        except Exception:
            verdict = SufficiencyVerdict(sufficient=bool(evidence), reasoning="Fallback: parse error.")

        history = list(state.get("sufficiency_history") or [])
        history.append(verdict)

        iteration = state.get("iteration", 0)
        max_iterations = state.get("max_iterations", settings.max_iterations)
        is_sufficient = verdict.sufficient or iteration >= max_iterations

        pending_sub_queries = []
        if not is_sufficient and verdict.missing_aspects:
            pending_sub_queries = [
                f"{question} focusing on {aspect}" for aspect in verdict.missing_aspects[:2]
            ]
        elif not is_sufficient:
            pending_sub_queries = [f"{question} additional details"]

        return {
            "sufficiency_history": history,
            "is_sufficient": is_sufficient,
            "pending_sub_queries": pending_sub_queries,
        }

    return sufficiency_node


def make_synthesize_node(llm_client: LLMClient):
    def synthesize_node(state: ResearchState) -> dict:
        question = state["question"]
        evidence = state.get("evidence") or []
        evidence_block = _format_evidence(evidence)
        prompt = f"Question: {question}\nEvidence:\n{evidence_block}"
        from app.models import LLMMessage

        messages = [
            LLMMessage(role="system", content=_SYNTHESIS_SYSTEM),
            LLMMessage(role="user", content=prompt),
        ]
        try:
            raw = llm_client.complete(messages)
            data = json.loads(_extract_json(raw))
            sections = data.get("sections", [])
        except Exception:
            sections = [
                {
                    "heading": "Summary",
                    "content": "Report synthesis failed to parse; see raw evidence in citations.",
                }
            ]
        return {"report_sections": sections}

    return synthesize_node


def _format_evidence(evidence: list[ScoredChunk]) -> str:
    lines = []
    for sc in evidence:
        marker = f"[{sc.chunk.doc_id}:{sc.chunk.chunk_id}]"
        snippet = sc.chunk.text.replace("\n", " ").strip()
        lines.append(f"{marker} {snippet}")
    return "\n".join(lines) if lines else "(no evidence retrieved)"


def _extract_json(raw: str) -> str:
    raw = raw.strip()
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("No JSON object found")
    return raw[start : end + 1]
