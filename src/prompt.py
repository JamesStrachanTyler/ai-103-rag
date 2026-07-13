"""Build the grounded chat prompt from retrieved context.

Learning focus: RAG quality is often as much about prompt design as retrieval.
Instruct the model to use only provided context and to admit gaps.
"""

from __future__ import annotations

from .store import RetrievedChunk

SYSTEM_PROMPT = """You are a careful assistant answering questions using only the
provided context excerpts from local documents.

Rules:
- Base your answer on the context. Prefer quoting or paraphrasing it.
- If the context is insufficient, say what is missing instead of guessing.
- When helpful, mention the source filename(s) from the context headers.
- Keep answers clear and concise.
"""


def format_context(chunks: list[RetrievedChunk]) -> str:
    if not chunks:
        return "(No context retrieved.)"

    parts: list[str] = []
    for i, chunk in enumerate(chunks, start=1):
        source = chunk.metadata.get("filename") or chunk.metadata.get("source") or "unknown"
        distance = chunk.distance
        score_line = f"distance={distance:.4f}" if distance is not None else "distance=n/a"
        parts.append(
            f"[Excerpt {i} | source={source} | {score_line}]\n{chunk.text}"
        )
    return "\n\n".join(parts)


def build_messages(question: str, chunks: list[RetrievedChunk]) -> list[dict[str, str]]:
    context = format_context(chunks)
    user_content = (
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer using the context above."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
