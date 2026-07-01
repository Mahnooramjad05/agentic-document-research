"""Pluggable LLM client.

Provider is selected via the LLM_PROVIDER env var:
  - "mock" (default): fully offline, deterministic, rule-based responses. Used by all
    tests so the suite never requires a paid API key.
  - "openai": uses the OpenAI SDK (requires OPENAI_API_KEY).
  - "anthropic": uses the Anthropic SDK (requires ANTHROPIC_API_KEY).

Every call site goes through `complete_json`, which asks the model to return
structured JSON matching a given pydantic schema and parses/validates the response.
This keeps the agentic loop and reranker provider-agnostic.
"""
from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from typing import Any, TypeVar

from pydantic import BaseModel

from app.config import settings
from app.models import LLMMessage

T = TypeVar("T", bound=BaseModel)


class LLMClient(ABC):
    @abstractmethod
    def complete(self, messages: list[LLMMessage]) -> str:
        """Return raw text completion for the given chat messages."""

    def complete_json(self, messages: list[LLMMessage], schema: type[T]) -> T:
        """Ask the model for JSON matching `schema` and parse/validate it.

        Falls back to extracting the first {...} block if the model wraps the JSON
        in prose or markdown fences.
        """
        raw = self.complete(messages)
        data = _extract_json(raw)
        return schema.model_validate(data)


def _extract_json(raw: str) -> dict[str, Any]:
    raw = raw.strip()
    # Strip markdown code fences if present.
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.DOTALL)
    if fence_match:
        raw = fence_match.group(1)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    # Fall back to grabbing the first balanced-looking {...} block.
    brace_match = re.search(r"\{.*\}", raw, re.DOTALL)
    if brace_match:
        return json.loads(brace_match.group(0))
    raise ValueError(f"Could not extract JSON from LLM response: {raw[:200]!r}")


class MockLLMClient(LLMClient):
    """Deterministic, offline, rule-based stand-in for a real LLM.

    This is NOT a language model -- it applies simple heuristics (keyword overlap,
    templated text) so that the full pipeline (planning -> retrieval -> sufficiency
    check -> synthesis) is exercisable and testable without any network access or API
    key. It is intentionally simple and documented as such; do not mistake its output
    for real generative quality.
    """

    def complete(self, messages: list[LLMMessage]) -> str:
        system = next((m.content for m in messages if m.role == "system"), "")
        user = next((m.content for m in reversed(messages) if m.role == "user"), "")

        if "research planner" in system.lower():
            return self._plan(user)
        if "sufficiency" in system.lower():
            return self._sufficiency(user)
        if "rerank" in system.lower():
            return self._rerank(user)
        if "synthesize" in system.lower() or "report" in system.lower():
            return self._synthesize(user)
        return json.dumps({"response": "mock response"})

    # -- Heuristic behaviours -------------------------------------------------
    def _plan(self, user: str) -> str:
        question = _extract_field(user, "Question") or user
        base = question.strip().rstrip("?")
        sub_queries = [
            {"query": base, "rationale": "Direct lookup of the core question."},
            {
                "query": f"{base} details and specifics",
                "rationale": "Broaden with a detail-oriented rephrasing to catch related chunks.",
            },
        ]
        return json.dumps({"sub_queries": sub_queries})

    def _sufficiency(self, user: str) -> str:
        question = _extract_field(user, "Question") or ""
        evidence = _extract_field(user, "Evidence") or ""
        q_terms = _keywords(question)
        ev_lower = evidence.lower()
        covered = [t for t in q_terms if t in ev_lower]
        missing = [t for t in q_terms if t not in ev_lower]
        coverage_ratio = len(covered) / max(len(q_terms), 1)
        # Deliberately conservative: needs decent term coverage AND at least 2 distinct
        # source chunks referenced, otherwise it asks for another iteration.
        distinct_sources = len(set(re.findall(r"\[([\w\-.]+):([\w\-]+)\]", evidence)))
        sufficient = coverage_ratio >= 0.6 and distinct_sources >= 2
        return json.dumps(
            {
                "sufficient": sufficient,
                "missing_aspects": missing[:5],
                "reasoning": (
                    f"Keyword coverage {coverage_ratio:.0%} across {distinct_sources} distinct "
                    "source chunks."
                ),
            }
        )

    def _rerank(self, user: str) -> str:
        # Expect a JSON-ish block of candidates: [{"id": "...", "text": "..."}, ...]
        # and a query. Score by simple keyword overlap as a stand-in for a real
        # cross-encoder / LLM judgment.
        query = _extract_field(user, "Query") or ""
        candidates_raw = _extract_field(user, "Candidates") or "[]"
        try:
            candidates = json.loads(candidates_raw)
        except json.JSONDecodeError:
            candidates = []
        q_terms = set(_keywords(query))
        scored = []
        for c in candidates:
            text_terms = set(_keywords(c.get("text", "")))
            overlap = len(q_terms & text_terms)
            scored.append({"id": c["id"], "score": float(overlap)})
        return json.dumps({"scores": scored})

    def _synthesize(self, user: str) -> str:
        question = _extract_field(user, "Question") or "the research question"
        evidence_block = _extract_field(user, "Evidence") or ""
        # Evidence block is expected as lines like: [doc_id:chunk_id] snippet text
        entries = re.findall(r"\[([\w\-.]+:[\w\-]+)\]\s*(.+)", evidence_block)
        bullet_lines = []
        for marker, text in entries[:8]:
            snippet = text.strip()
            if len(snippet) > 220:
                snippet = snippet[:220].rsplit(" ", 1)[0] + "..."
            bullet_lines.append(f"- {snippet} [{marker}]")
        findings = "\n".join(bullet_lines) if bullet_lines else "No evidence retrieved."
        sections = [
            {
                "heading": "Summary",
                "content": (
                    f"This synthetic mock-LLM summary addresses: {question.strip()}. "
                    "Findings below are grounded in the retrieved source chunks."
                ),
            },
            {"heading": "Key Findings", "content": findings},
        ]
        return json.dumps({"sections": sections})


def _extract_field(text: str, label: str) -> str | None:
    """Pull a labeled block like 'Question: ...' or 'Evidence:\\n...' out of a prompt."""
    pattern = rf"{re.escape(label)}\s*:\s*(.*?)(?=\n[A-Z][a-zA-Z \-]*:\s|\Z)"
    match = re.search(pattern, text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return None


def _keywords(text: str) -> list[str]:
    stopwords = {
        "the", "a", "an", "and", "or", "of", "to", "in", "is", "are", "for", "on",
        "what", "how", "does", "do", "with", "this", "that", "it", "as", "by", "be",
        "was", "were", "at", "from", "which",
    }
    words = re.findall(r"[a-zA-Z0-9\-]+", text.lower())
    return [w for w in words if w not in stopwords and len(w) > 2]


class OpenAIClient(LLMClient):
    def __init__(self) -> None:
        from openai import OpenAI  # local import so the package is optional

        if not settings.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is not set but LLM_PROVIDER=openai")
        self._client = OpenAI(api_key=settings.openai_api_key)

    def complete(self, messages: list[LLMMessage]) -> str:
        response = self._client.chat.completions.create(
            model=settings.llm_model,
            messages=[{"role": m.role, "content": m.content} for m in messages],
            temperature=0.0,
        )
        return response.choices[0].message.content or ""


class AnthropicClient(LLMClient):
    def __init__(self) -> None:
        import anthropic  # local import so the package is optional

        if not settings.anthropic_api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set but LLM_PROVIDER=anthropic")
        self._client = anthropic.Anthropic(api_key=settings.anthropic_api_key)

    def complete(self, messages: list[LLMMessage]) -> str:
        system = "\n".join(m.content for m in messages if m.role == "system")
        chat = [{"role": m.role, "content": m.content} for m in messages if m.role != "system"]
        response = self._client.messages.create(
            model=settings.llm_model,
            max_tokens=2000,
            system=system or None,
            messages=chat,
        )
        return "".join(block.text for block in response.content if hasattr(block, "text"))


def get_llm_client(provider: str | None = None) -> LLMClient:
    provider = (provider or settings.llm_provider).strip().lower()
    if provider == "openai":
        return OpenAIClient()
    if provider == "anthropic":
        return AnthropicClient()
    return MockLLMClient()
