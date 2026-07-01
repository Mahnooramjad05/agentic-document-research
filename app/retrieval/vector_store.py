"""Thin wrapper around a local/embedded Chroma collection.

Chroma runs fully in-process (PersistentClient writes to a local directory, no
external server process required), which satisfies the "vector database... in
local/embedded mode" requirement without needing Docker-for-a-database or network
access.
"""
from __future__ import annotations

from pathlib import Path

import chromadb

from app.config import settings
from app.embeddings import EmbeddingModel, get_embedding_model
from app.models import Chunk


class VectorStore:
    def __init__(
        self,
        persist_dir: str | None = None,
        collection_name: str | None = None,
        embedding_model: EmbeddingModel | None = None,
    ) -> None:
        self.persist_dir = persist_dir or settings.vector_store_dir
        self.collection_name = collection_name or settings.collection_name
        self.embedding_model = embedding_model or get_embedding_model()
        Path(self.persist_dir).mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=self.persist_dir)
        # embedding_function=None: we compute and pass embeddings ourselves so the
        # store never tries to download its own model.
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name, embedding_function=None
        )

    def reset(self) -> None:
        try:
            self._client.delete_collection(self.collection_name)
        except Exception:
            pass
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name, embedding_function=None
        )

    def add_chunks(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        texts = [c.text for c in chunks]
        embeddings = self.embedding_model.embed(texts)
        ids = [f"{c.doc_id}::{c.chunk_id}" for c in chunks]
        metadatas = [
            {
                "doc_id": c.doc_id,
                "chunk_id": c.chunk_id,
                "domain": c.domain,
                "source_path": c.source_path,
                "chunk_index": c.chunk_index,
            }
            for c in chunks
        ]
        self._collection.add(ids=ids, embeddings=embeddings, documents=texts, metadatas=metadatas)

    def count(self) -> int:
        return self._collection.count()

    def query(
        self, query_text: str, top_k: int = 10, domain: str | None = None
    ) -> list[tuple[Chunk, float]]:
        """Dense similarity search. Returns (Chunk, similarity_score) pairs, higher is
        better (similarity_score = 1 - cosine_distance, roughly in [0, 2])."""
        if self.count() == 0:
            return []
        query_embedding = self.embedding_model.embed_one(query_text)
        where = {"domain": domain} if domain else None
        result = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, self.count()),
            where=where,
        )
        chunks_with_scores: list[tuple[Chunk, float]] = []
        ids = result.get("ids", [[]])[0]
        docs = result.get("documents", [[]])[0]
        metas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]
        for _id, doc_text, meta, distance in zip(ids, docs, metas, distances):
            chunk = Chunk(
                doc_id=meta["doc_id"],
                chunk_id=meta["chunk_id"],
                domain=meta["domain"],
                source_path=meta["source_path"],
                text=doc_text,
                chunk_index=meta["chunk_index"],
            )
            similarity = 1.0 - distance
            chunks_with_scores.append((chunk, similarity))
        return chunks_with_scores

    def get_all_chunks(self, domain: str | None = None) -> list[Chunk]:
        where = {"domain": domain} if domain else None
        result = self._collection.get(where=where)
        chunks = []
        for doc_text, meta in zip(result.get("documents", []), result.get("metadatas", [])):
            chunks.append(
                Chunk(
                    doc_id=meta["doc_id"],
                    chunk_id=meta["chunk_id"],
                    domain=meta["domain"],
                    source_path=meta["source_path"],
                    text=doc_text,
                    chunk_index=meta["chunk_index"],
                )
            )
        return chunks
