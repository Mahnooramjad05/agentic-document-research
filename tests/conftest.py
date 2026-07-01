"""Shared pytest fixtures.

All tests force LLM_PROVIDER=mock and EMBEDDING_PROVIDER=local (the defaults) so the
suite runs fully offline with no API key and no model download, and each test gets
an isolated temp directory for its Chroma collection so tests never share state or
touch the real data/chroma/ directory used by the running app.
"""
from __future__ import annotations

import os
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

os.environ.setdefault("LLM_PROVIDER", "mock")
os.environ.setdefault("EMBEDDING_PROVIDER", "local")

import pytest  # noqa: E402

from app.ingestion.pipeline import ingest_directory  # noqa: E402
from app.retrieval.vector_store import VectorStore  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DOCS_DIR = PROJECT_ROOT / "sample_docs"


@pytest.fixture
def temp_vector_store(tmp_path: Path) -> VectorStore:
    persist_dir = tmp_path / "chroma"
    collection_name = f"test-{uuid.uuid4().hex[:8]}"
    return VectorStore(persist_dir=str(persist_dir), collection_name=collection_name)


@pytest.fixture
def ingested_store(temp_vector_store: VectorStore) -> VectorStore:
    """A vector store pre-populated with the full sample_docs/ corpus."""
    ingest_directory(root_dir=SAMPLE_DOCS_DIR, vector_store=temp_vector_store, reset=True)
    return temp_vector_store
