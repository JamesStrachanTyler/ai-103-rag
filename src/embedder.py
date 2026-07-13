"""Embed text via LM Studio's OpenAI-compatible `/v1/embeddings` API.

Learning focus: embeddings turn text into dense vectors so similar meaning
lands nearby in vector space. This project uses embedding-gemma through
LM Studio so both embedding and chat stay on the same local stack.
"""

from __future__ import annotations

from openai import OpenAI

from .config import Settings


class Embedder:
    def __init__(self, settings: Settings, client: OpenAI | None = None) -> None:
        self.settings = settings
        self.client = client or OpenAI(
            base_url=settings.lm_studio_base_url,
            api_key="lm-studio",  # LM Studio ignores the key; client requires one
        )
        self.model = settings.embedding_model

    def embed_texts(self, texts: list[str], *, batch_size: int = 32) -> list[list[float]]:
        if not texts:
            return []

        vectors: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            response = self.client.embeddings.create(model=self.model, input=batch)
            # API returns items with an index; sort to preserve order
            ordered = sorted(response.data, key=lambda item: item.index)
            vectors.extend(item.embedding for item in ordered)
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self.embed_texts([text])[0]
