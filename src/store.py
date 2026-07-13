"""Persist and query chunk embeddings with Chroma.

Learning focus: a vector store is just (id, vector, document text, metadata)
plus a similarity search. Persistence means you ingest once and ask many times.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import chromadb

from .chunker import Chunk
from .config import Settings
from .verbose import VerboseLogger


@dataclass
class RetrievedChunk:
    text: str
    metadata: dict[str, Any]
    distance: float | None
    id: str


class VectorStore:
    def __init__(
        self,
        settings: Settings,
        log: VerboseLogger | None = None,
    ) -> None:
        self.settings = settings
        self.log = log or VerboseLogger(False)

        self.log.startup(
            f"Ensuring Chroma directory exists: {settings.chroma_path}"
        )
        self.settings.chroma_path.mkdir(parents=True, exist_ok=True)

        self.log.startup(
            "Opening Chroma PersistentClient "
            "(can take a while on network/slow disks — wait for the next line)..."
        )
        self._client = chromadb.PersistentClient(path=str(settings.chroma_path))
        self.log.startup("Chroma client ready; getting/creating collection...")

        self._collection = self._client.get_or_create_collection(
            name=settings.chroma_collection,
            metadata={"hnsw:space": "cosine"},
        )
        self.log.startup(
            f"Collection ready: {settings.chroma_collection} "
            f"({self._collection.count()} chunk(s) already stored)"
        )

    @property
    def collection(self):
        return self._collection

    def count(self) -> int:
        return self._collection.count()

    def reset(self) -> None:
        """Drop and recreate the collection (useful before a full re-ingest)."""
        self._client.delete_collection(self.settings.chroma_collection)
        self._collection = self._client.get_or_create_collection(
            name=self.settings.chroma_collection,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(self, chunks: list[Chunk], embeddings: list[list[float]]) -> int:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings length mismatch")
        if not chunks:
            return 0

        ids: list[str] = []
        documents: list[str] = []
        metadatas: list[dict[str, str]] = []

        for chunk in chunks:
            source = chunk.metadata.get("source", "unknown")
            index = chunk.metadata.get("chunk_index", "0")
            # Stable-ish id so re-ingesting the same file overwrites cleanly
            chunk_id = f"{source}::{index}"
            ids.append(chunk_id)
            documents.append(chunk.text)
            # Chroma metadata values must be scalar
            metadatas.append({k: str(v) for k, v in chunk.metadata.items()})

        self._collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )
        return len(chunks)

    def query(
        self,
        embedding: list[float],
        *,
        top_k: int,
    ) -> list[RetrievedChunk]:
        if self.count() == 0:
            return []

        result = self._collection.query(
            query_embeddings=[embedding],
            n_results=min(top_k, self.count()),
            include=["documents", "metadatas", "distances"],
        )

        ids = (result.get("ids") or [[]])[0]
        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]

        retrieved: list[RetrievedChunk] = []
        for i, chunk_id in enumerate(ids):
            retrieved.append(
                RetrievedChunk(
                    id=chunk_id,
                    text=documents[i] or "",
                    metadata=dict(metadatas[i] or {}),
                    distance=distances[i] if distances else None,
                )
            )
        return retrieved
