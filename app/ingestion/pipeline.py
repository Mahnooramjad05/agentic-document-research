"""Document ingestion pipeline: load -> chunk -> embed -> store."""
from __future__ import annotations

import re
from pathlib import Path

from app.config import settings
from app.ingestion.chunking import chunk_text
from app.ingestion.loaders import iter_domain_documents, load_document_text
from app.models import Chunk
from app.retrieval.vector_store import VectorStore


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return slug or "doc"


def build_chunks_for_file(domain: str, file_path: Path, chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    text = load_document_text(file_path)
    doc_id = _slugify(file_path.stem)
    text_chunks = chunk_text(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = []
    for tc in text_chunks:
        chunk_id = f"chunk-{tc.index}"
        chunks.append(
            Chunk(
                doc_id=doc_id,
                chunk_id=chunk_id,
                domain=domain,
                source_path=str(file_path),
                text=tc.text,
                chunk_index=tc.index,
            )
        )
    return chunks


def ingest_directory(
    root_dir: str | Path | None = None,
    vector_store: VectorStore | None = None,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    reset: bool = True,
) -> dict[str, int]:
    """Ingest every supported document under root_dir/<domain>/* into the vector store.

    Returns a summary dict: {"documents": N, "chunks": M, "domains": D}.
    """
    root = Path(root_dir or settings.sample_docs_dir)
    store = vector_store or VectorStore()
    if reset:
        store.reset()

    size = chunk_size or settings.chunk_size
    overlap = chunk_overlap or settings.chunk_overlap

    all_chunks: list[Chunk] = []
    domains: set[str] = set()
    doc_count = 0
    for domain, file_path in iter_domain_documents(root):
        domains.add(domain)
        doc_count += 1
        all_chunks.extend(build_chunks_for_file(domain, file_path, size, overlap))

    store.add_chunks(all_chunks)
    return {"documents": doc_count, "chunks": len(all_chunks), "domains": len(domains)}
