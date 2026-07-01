"""LangGraph wiring for the agentic research loop.

Graph shape:

    plan -> retrieve -> rerank -> check_sufficiency --(insufficient & budget left)--> retrieve
                                          |
                                          +--(sufficient OR budget exhausted)--> synthesize -> END

`check_sufficiency` is a conditional-edge router: it inspects `state["is_sufficient"]`
(set by the sufficiency node) to decide whether to loop back for another retrieval
round or proceed to synthesis. `max_iterations` bounds the loop so it always
terminates even if the LLM/mock never reports sufficiency.
"""
from __future__ import annotations

from langgraph.graph import END, StateGraph

from app.agent.nodes import (
    make_plan_node,
    make_rerank_node,
    make_retrieve_node,
    make_sufficiency_node,
    make_synthesize_node,
)
from app.agent.state import ResearchState
from app.llm import LLMClient
from app.retrieval.bm25_index import BM25Index
from app.retrieval.vector_store import VectorStore


def _route_after_sufficiency(state: ResearchState) -> str:
    if state.get("is_sufficient"):
        return "synthesize"
    return "retrieve"


def build_research_graph(
    vector_store: VectorStore,
    llm_client: LLMClient,
    bm25_index_provider,
):
    """Construct and compile the LangGraph StateGraph for the research loop.

    `bm25_index_provider` is a callable(domain) -> BM25Index, allowing the caller to
    supply a fresh or cached BM25 index scoped to the current corpus/domain.
    """
    graph = StateGraph(ResearchState)

    graph.add_node("plan", make_plan_node(llm_client))
    graph.add_node("retrieve", make_retrieve_node(vector_store, bm25_index_provider))
    graph.add_node("rerank", make_rerank_node(llm_client))
    graph.add_node("check_sufficiency", make_sufficiency_node(llm_client))
    graph.add_node("synthesize", make_synthesize_node(llm_client))

    graph.set_entry_point("plan")
    graph.add_edge("plan", "retrieve")
    graph.add_edge("retrieve", "rerank")
    graph.add_edge("rerank", "check_sufficiency")
    graph.add_conditional_edges(
        "check_sufficiency",
        _route_after_sufficiency,
        {"retrieve": "retrieve", "synthesize": "synthesize"},
    )
    graph.add_edge("synthesize", END)

    return graph.compile()
