"""Centralized configuration loaded from environment variables (.env supported).

Every knob that affects retrieval, reranking, or the agentic loop lives here so the
rest of the codebase never reads os.environ directly. Defaults are chosen so the whole
project runs fully offline with the mock LLM and the local hashing embedder -- no API
key and no model download required.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _bool_env(name: str, default: bool) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


def _int_env(name: str, default: int) -> int:
    val = os.getenv(name)
    if val is None or val.strip() == "":
        return default
    try:
        return int(val)
    except ValueError:
        return default


def _float_env(name: str, default: float) -> float:
    val = os.getenv(name)
    if val is None or val.strip() == "":
        return default
    try:
        return float(val)
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    # --- LLM provider selection ---
    # "mock" (default, offline/deterministic), "openai", or "anthropic".
    llm_provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "mock").strip().lower())
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "gpt-4o-mini"))
    openai_api_key: str | None = field(default_factory=lambda: os.getenv("OPENAI_API_KEY") or None)
    anthropic_api_key: str | None = field(default_factory=lambda: os.getenv("ANTHROPIC_API_KEY") or None)

    # --- Embeddings ---
    # "local" (default hashing embedder, offline, deterministic) or "openai".
    embedding_provider: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_PROVIDER", "local").strip().lower()
    )
    embedding_dim: int = field(default_factory=lambda: _int_env("EMBEDDING_DIM", 384))

    # --- Vector store ---
    vector_store_dir: str = field(
        default_factory=lambda: os.getenv("VECTOR_STORE_DIR", str(PROJECT_ROOT / "data" / "chroma"))
    )
    collection_name: str = field(default_factory=lambda: os.getenv("COLLECTION_NAME", "documents"))

    # --- Chunking ---
    chunk_size: int = field(default_factory=lambda: _int_env("CHUNK_SIZE", 800))
    chunk_overlap: int = field(default_factory=lambda: _int_env("CHUNK_OVERLAP", 150))

    # --- Hybrid retrieval ---
    hybrid_top_k: int = field(default_factory=lambda: _int_env("HYBRID_TOP_K", 10))
    bm25_weight: float = field(default_factory=lambda: _float_env("BM25_WEIGHT", 0.5))
    dense_weight: float = field(default_factory=lambda: _float_env("DENSE_WEIGHT", 0.5))
    fusion_method: str = field(default_factory=lambda: os.getenv("FUSION_METHOD", "rrf").strip().lower())
    rrf_k: int = field(default_factory=lambda: _int_env("RRF_K", 60))

    # --- Reranking ---
    rerank_top_k: int = field(default_factory=lambda: _int_env("RERANK_TOP_K", 5))
    reranker: str = field(default_factory=lambda: os.getenv("RERANKER", "llm").strip().lower())

    # --- Agentic planning loop ---
    max_iterations: int = field(default_factory=lambda: _int_env("MAX_ITERATIONS", 3))
    max_subqueries_per_plan: int = field(
        default_factory=lambda: _int_env("MAX_SUBQUERIES_PER_PLAN", 3)
    )

    sample_docs_dir: str = field(
        default_factory=lambda: os.getenv("SAMPLE_DOCS_DIR", str(PROJECT_ROOT / "sample_docs"))
    )


settings = Settings()
