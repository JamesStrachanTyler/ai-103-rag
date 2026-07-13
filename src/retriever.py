"""Retrieve top-k chunks for a query embedding.

Learning focus: retrieval is the "R" in RAG. Everything after this step
depends on whether the right context was selected.
"""

from __future__ import annotations

from .embedder import Embedder
from .store import RetrievedChunk, VectorStore


class Retriever:
    def __init__(self, embedder: Embedder, store: VectorStore, *, top_k: int) -> None:
        self.embedder = embedder
        self.store = store
        self.top_k = top_k

    def retrieve(self, query: str, *, top_k: int | None = None) -> list[RetrievedChunk]:
        k = top_k if top_k is not None else self.top_k
        query_embedding = self.embedder.embed_query(query)
        return self.store.query(query_embedding, top_k=k)
