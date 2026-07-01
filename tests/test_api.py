"""Tests for the FastAPI layer: GET /health and POST /research."""
from __future__ import annotations

from pathlib import Path

import app.api.main as main_module
from app.ingestion.pipeline import ingest_directory
from fastapi.testclient import TestClient

SAMPLE_DOCS_DIR = Path(__file__).resolve().parent.parent / "sample_docs"


def _client_with_ingested_store(ingested_store) -> TestClient:
    # Point the API module's singleton at our pre-populated, isolated test store so
    # the test never touches the real data/chroma/ directory.
    main_module._vector_store = ingested_store
    return TestClient(main_module.app)


def test_health_endpoint_reports_ok(ingested_store):
    client = _client_with_ingested_store(ingested_store)
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["vector_store_documents"] > 0
    assert body["llm_provider"] == "mock"


def test_health_endpoint_on_empty_store(temp_vector_store):
    main_module._vector_store = temp_vector_store
    client = TestClient(main_module.app)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["vector_store_documents"] == 0


def test_research_endpoint_returns_grounded_report(ingested_store):
    client = _client_with_ingested_store(ingested_store)
    payload = {
        "question": "What are the risk factors and management steps for hypertension?",
        "domain": "medical",
    }
    response = client.post("/research", json=payload)
    assert response.status_code == 200
    body = response.json()

    assert body["question"] == payload["question"]
    assert body["domain_filter"] == "medical"
    assert body["sections"]
    assert body["citations"]
    for citation in body["citations"]:
        assert citation["domain"] == "medical"
        assert citation["marker"].startswith("[") and citation["marker"].endswith("]")
    assert body["iterations_used"] >= 1


def test_research_endpoint_rejects_short_question(ingested_store):
    client = _client_with_ingested_store(ingested_store)
    response = client.post("/research", json={"question": "hi"})
    assert response.status_code == 422


def test_research_endpoint_on_empty_store_returns_400(temp_vector_store):
    main_module._vector_store = temp_vector_store
    client = TestClient(main_module.app)
    response = client.post("/research", json={"question": "What is covered by a demo policy?"})
    assert response.status_code == 400
