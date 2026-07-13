"""Split documents into overlapping character chunks.

Learning focus: chunk size and overlap are the first knobs that affect
retrieval quality. Too small → missing context. Too large → noisy matches
and higher embedding cost. Overlap helps sentences that straddle boundaries.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .loader import Document


@dataclass
class Chunk:
    text: str
    metadata: dict[str, str] = field(default_factory=dict)


def chunk_text(
    text: str,
    *,
    chunk_size: int,
    chunk_overlap: int,
    metadata: dict[str, str] | None = None,
) -> list[Chunk]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size")

    cleaned = " ".join(text.split())
    if not cleaned:
        return []

    base_meta = dict(metadata or {})
    chunks: list[Chunk] = []
    start = 0
    index = 0
    length = len(cleaned)

    while start < length:
        end = min(start + chunk_size, length)
        piece = cleaned[start:end].strip()
        if piece:
            meta = {
                **base_meta,
                "chunk_index": str(index),
                "char_start": str(start),
                "char_end": str(end),
            }
            chunks.append(Chunk(text=piece, metadata=meta))
            index += 1

        if end >= length:
            break
        start = end - chunk_overlap

    return chunks


def chunk_documents(
    documents: list[Document],
    *,
    chunk_size: int,
    chunk_overlap: int,
) -> list[Chunk]:
    all_chunks: list[Chunk] = []
    for doc in documents:
        all_chunks.extend(
            chunk_text(
                doc.text,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                metadata=doc.metadata,
            )
        )
    return all_chunks
