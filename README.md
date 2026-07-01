# Agentic Document Research & Report Generation

An agentic RAG system that plans multi-step research over a document collection, retrieves evidence with hybrid search and reranking, checks whether that evidence is sufficient, iterates when it is not, and synthesizes a structured, source-grounded report with traceable citations.

## Overview

This project implements an autonomous research agent that, given a natural-language question, breaks it into sub-queries, retrieves evidence for each using a hybrid (keyword + dense) search pipeline, reranks the fused candidates, and checks whether the accumulated evidence is sufficient to answer the original question. If not, it refines its sub-queries and retrieves again, up to a configurable iteration budget. Once sufficient (or the budget is exhausted), it synthesizes a final report where every claim carries an inline citation back to the exact source chunk it came from.

The retrieval and agentic layers are domain-agnostic: the same code ingests and answers questions over three unrelated bundled sample corpora (medical, legal, insurance) with no domain-specific logic, demonstrating the transferability described in the project brief.

**All sample documents in `sample_docs/` are synthetic, author-written demo content for this portfolio project.** They do not contain real patient records, real case law, or real insurance policies, and none of the content should be used for actual medical, legal, or insurance decisions. Every sample file is explicitly labeled as synthetic/fictional inline.

## Key Features

- **Document ingestion pipeline** for `.txt`, `.md`, and `.pdf` (via `pypdf`) sources, with overlapping fixed-size chunking and embedding into a local vector store.
- **Hybrid retrieval**: BM25 sparse keyword search (`rank_bm25`) fused with dense embedding similarity search, combined via Reciprocal Rank Fusion (default) or weighted score fusion.
- **Reranking stage**: an LLM-based reranker re-scores the fused top-k candidates before they reach the synthesizer (see "Reranker design choice" below for why this approach was picked over a bundled cross-encoder model).
- **Agentic planning loop (LangGraph)**: plans sub-queries, retrieves, checks evidence sufficiency via structured LLM output, and iterates (refining sub-queries) up to a max number of iterations.
- **Source-grounded report synthesis**: every claim in the report carries an inline `[doc_id:chunk_id]` citation marker, and the API only returns citations that are verified to map back to a real retrieved chunk -- unverifiable/fabricated citations are dropped rather than surfaced.
- **Pluggable LLM backend**: `mock` (fully offline, deterministic, default), `openai`, or `anthropic`, selected via `LLM_PROVIDER`.
- **Pluggable embedding backend**: a dependency-free local hashing embedder (default) or real OpenAI embeddings, selected via `EMBEDDING_PROVIDER`.
- **FastAPI service** exposing `POST /research` and `GET /health`.
- **Domain filtering**: retrieval and the agentic loop can be scoped to a single domain (`medical`, `legal`, `insurance`, or any custom domain folder name).
- **Local/embedded vector store** (Chroma `PersistentClient`) -- no external database server or network access required.
- **Test suite** covering chunking, hybrid retrieval behaviour, the sufficiency check's iteration trigger, and end-to-end citation traceability, all running against the mock LLM with no API key required.

## Tech Stack

- Python 3.11+ (developed and tested on Python 3.14)
- FastAPI + Uvicorn
- LangGraph (agentic planning loop) and LangChain-core (message/schema utilities)
- Chroma (`chromadb`, embedded/local mode) as the vector store
- `rank_bm25` for sparse keyword retrieval
- `pypdf` for PDF ingestion
- OpenAI and Anthropic SDKs (optional, only used if configured)
- Pydantic v2 for all data models and API schemas
- pytest + httpx for testing
- Docker

## Architecture

```
sample_docs/{medical,legal,insurance}/*.{txt,md,pdf}
            |
            v
   [Ingestion pipeline]   app/ingestion/
     load -> chunk (overlapping, size/overlap configurable) -> embed -> upsert into Chroma
            |
            v
   [Hybrid retrieval]     app/retrieval/hybrid.py, bm25_index.py, vector_store.py
     BM25 sparse search  +  dense embedding search  ->  score fusion (RRF or weighted)
            |
            v
   [Reranking]            app/retrieval/reranker.py
     LLM-based reranker re-scores the fused top-k candidates
            |
            v
   [Agentic planning loop]  app/agent/  (LangGraph StateGraph)
     plan sub-queries -> retrieve+rerank -> check sufficiency (structured LLM output)
        |__________________________ loop if insufficient (refine sub-queries) __________|
        (bounded by MAX_ITERATIONS, always terminates)
            |
            v
   [Report synthesis]      app/agent/nodes.py (synthesize node)
     LLM writes structured sections with inline [doc_id:chunk_id] citations
            |
            v
   [Grounding filter]      app/agent/orchestrator.py
     citations are cross-checked against actually-retrieved chunks; untraceable
     citations are dropped before the response is returned
            |
            v
   FastAPI: POST /research -> ResearchReport (sections + verified citations)
```

### Why hybrid retrieval + reranking

BM25 is strong at exact keyword/terminology matches (e.g. a rare drug code or license name) but blind to paraphrases. Dense embedding search captures loose semantic/token overlap but can under-rank a document that uses very different wording than the query. Fusing both (via RRF by default) gives a candidate pool that neither retriever produces alone -- this is demonstrated directly in `tests/test_hybrid_retrieval.py`, which constructs a corpus where a rare-keyword document and unrelated distractors are used to show BM25, dense, and fused rankings diverge, and that fusion reliably surfaces the true match.

The reranking stage then takes that fused top-k and reorders it using a second, independent relevance judgment (LLM-based) before it reaches the synthesizer, which is a common production RAG pattern for tightening precision at the top of the ranking.

### Reranker design choice (documented honestly)

A real cross-encoder reranker (e.g. a `sentence-transformers` `CrossEncoder` such as `ms-marco-MiniLM`) requires downloading a model of a few hundred MB, which is not reliably runnable in an offline/sandboxed environment and is heavy to bundle in a demo repo. This project instead implements an **LLM-based reranker** (`app/retrieval/reranker.py`): the fused top-k candidates are sent to the configured LLM client (the offline mock client by default, or a real OpenAI/Anthropic model if configured) with a prompt asking for a structured relevance score per candidate. This is a legitimate, widely used reranking approach ("LLM-as-reranker") and, importantly, it exercises the exact same code path regardless of which LLM backs it -- swapping in a real model changes reranking quality, not the pipeline.

### Why a local hashing embedder by default

Similarly, running a real sentence-embedding model would require a model download that this sandboxed environment cannot rely on. The default embedder (`app/embeddings.py`, `LocalHashingEmbedder`) is a deterministic hashing-trick bag-of-words vectorizer: each token is hashed into a fixed-size vector with sign flips and L2-normalized. It has zero external dependencies, needs no download, and is stable/comparable across runs -- enough to demonstrate a genuine hybrid dense+sparse pipeline end-to-end. It is intentionally weaker than a trained neural embedding model at capturing synonyms/semantics; if `OPENAI_API_KEY` is set and `EMBEDDING_PROVIDER=openai`, real `text-embedding-3-small` embeddings are used instead with no other code changes.

### Domain-agnostic architecture

None of the ingestion, chunking, retrieval, reranking, or agentic-loop code references "medical", "legal", or "insurance" by name. Domain is purely a folder name under `sample_docs/` and a metadata field (`domain`) attached to each chunk, optionally used as a filter. `tests/test_end_to_end.py::test_pipeline_is_domain_agnostic_across_all_three_sample_domains` runs the identical pipeline against all three bundled sample corpora and asserts each produces grounded, domain-correct citations, which is the demonstrable proxy for the CV's "domain-agnostic architecture... transferable across medical, legal, and insurance knowledge bases" claim.

## Setup / Installation

Requires Python 3.11+.

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate    # macOS/Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Copy the environment template (defaults already run fully offline)
copy .env.example .env         # Windows
# cp .env.example .env          # macOS/Linux

# 4. Ingest the bundled synthetic sample documents into the local vector store
python scripts/ingest.py

# 5. Run the API
uvicorn app.api.main:app --reload
```

The API will be available at `http://127.0.0.1:8000`, with interactive docs at `http://127.0.0.1:8000/docs`.

### Running with Docker

```bash
docker build -t agentic-document-research .
docker run -p 8000:8000 agentic-document-research
```

The image ingests the bundled `sample_docs/` at build time, so the container serves `/research` immediately on start. Mount a volume at `/app/data` if you want the vector store to persist across container restarts.

## Usage

### Ingest documents

```bash
python scripts/ingest.py
# or point it at your own corpus (one subfolder per domain):
python scripts/ingest.py --source-dir path/to/your/docs
```

### Run tests

```bash
pytest -q
```

All tests run against the mock LLM (`LLM_PROVIDER=mock`, the default) and the local embedder, so no API key or network access is required.

### Example request

```bash
curl -X POST http://127.0.0.1:8000/research \
  -H "Content-Type: application/json" \
  -d '{
        "question": "What are the risk factors and management steps for hypertension?",
        "domain": "medical"
      }'
```

### Example response (abridged)

```json
{
  "question": "What are the risk factors and management steps for hypertension?",
  "domain_filter": "medical",
  "sections": [
    {
      "heading": "Summary",
      "content": "This synthetic mock-LLM summary addresses: ... Findings below are grounded in the retrieved source chunks."
    },
    {
      "heading": "Key Findings",
      "content": "- High sodium intake, obesity, chronic stress, and smoking are listed as risk factors... [hypertension-overview:chunk-1]\n- Management steps include reduced sodium intake, exercise, medication, and monitoring... [hypertension-overview:chunk-0]"
    }
  ],
  "citations": [
    {
      "marker": "[hypertension-overview:chunk-1]",
      "doc_id": "hypertension-overview",
      "chunk_id": "chunk-1",
      "domain": "medical",
      "source_path": "sample_docs/medical/hypertension_overview.txt",
      "text_snippet": "records.\n- Smoking, per the demo dataset entries...."
    }
  ],
  "iterations_used": 1,
  "sub_queries_used": [
    "What are the risk factors and management steps for hypertension",
    "What are the risk factors and management steps for hypertension details and specifics"
  ],
  "sufficiency_history": [
    { "sufficient": true, "missing_aspects": ["steps"], "reasoning": "Keyword coverage 80% across 9 distinct source chunks." }
  ]
}
```

Every entry in `citations` is cross-checked against a chunk that was actually retrieved during that request -- the API never returns a citation it cannot trace back to ingested content.

### GET /health

```bash
curl http://127.0.0.1:8000/health
```

```json
{ "status": "ok", "vector_store_documents": 25, "llm_provider": "mock", "embedding_provider": "local" }
```

## Environment Variables

All variables are optional; defaults produce a fully offline, deterministic setup. See `.env.example` for the full list. Key ones:

| Variable | Default | Description |
|---|---|---|
| `LLM_PROVIDER` | `mock` | `mock` (offline/deterministic), `openai`, or `anthropic`. |
| `LLM_MODEL` | `gpt-4o-mini` | Model name passed to the OpenAI/Anthropic SDK when not using `mock`. |
| `OPENAI_API_KEY` | (unset) | Required only if `LLM_PROVIDER=openai` or `EMBEDDING_PROVIDER=openai`. |
| `ANTHROPIC_API_KEY` | (unset) | Required only if `LLM_PROVIDER=anthropic`. |
| `EMBEDDING_PROVIDER` | `local` | `local` (offline hashing embedder) or `openai`. |
| `EMBEDDING_DIM` | `384` | Dimensionality of the local hashing embedder's vectors. |
| `VECTOR_STORE_DIR` | `./data/chroma` | Local Chroma persistence directory (gitignored). |
| `COLLECTION_NAME` | `documents` | Chroma collection name. |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `800` / `150` | Chunking window size and overlap, in characters. |
| `HYBRID_TOP_K` | `10` | Number of fused candidates returned per hybrid search call. |
| `BM25_WEIGHT` / `DENSE_WEIGHT` | `0.5` / `0.5` | Weights used when `FUSION_METHOD=weighted`. |
| `FUSION_METHOD` | `rrf` | `rrf` (Reciprocal Rank Fusion) or `weighted`. |
| `RRF_K` | `60` | RRF constant. |
| `RERANK_TOP_K` | `5` | Number of candidates kept after reranking. |
| `MAX_ITERATIONS` | `3` | Max agentic planning-loop iterations before forcing synthesis. |
| `MAX_SUBQUERIES_PER_PLAN` | `3` | Max sub-queries generated per planning step. |
| `SAMPLE_DOCS_DIR` | `./sample_docs` | Directory ingested by `scripts/ingest.py` by default. |

## Project Structure

```
app/
  agent/         LangGraph state, nodes, graph wiring, and orchestrator
  api/           FastAPI app, request/response schemas
  ingestion/     Loaders, chunking, ingestion pipeline
  retrieval/     BM25 index, vector store, hybrid fusion, reranker
  config.py      Centralized environment-driven settings
  embeddings.py  Pluggable embedding backends
  llm.py         Pluggable LLM client (mock/OpenAI/Anthropic)
  models.py      Shared pydantic models
sample_docs/     Synthetic demo corpora: medical/, legal/, insurance/
scripts/
  ingest.py      CLI ingestion entry point
tests/           pytest suite (chunking, hybrid retrieval, sufficiency, end-to-end, API)
```

## Limitations (honestly documented)

- The default embedder is a hashing bag-of-words vectorizer, not a trained neural embedding model -- it captures token overlap, not deep semantics. Swap in `EMBEDDING_PROVIDER=openai` for real semantic embeddings.
- The default reranker is LLM-based rather than a bundled cross-encoder model, for the offline-runnability reasons documented above.
- The mock LLM client is a deterministic, rule-based stand-in for a real language model, used so the full pipeline and test suite work with zero API cost/key. Report prose quality with `LLM_PROVIDER=mock` is intentionally simple; set `LLM_PROVIDER=openai` or `anthropic` for real generative synthesis.
- Sample corpora are small (12 short synthetic documents, 4 per domain) -- sized for demonstrating the pipeline mechanics, not for benchmarking retrieval quality at scale.
