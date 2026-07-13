"""Load runtime settings from environment variables / `.env`.

Learning focus: keep knobs (chunk size, top-k, model ids) outside code so you
can experiment without editing the pipeline.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Project root = parent of src/
ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    lm_studio_base_url: str
    chat_model: str
    embedding_model: str
    chunk_size: int
    chunk_overlap: int
    top_k: int
    chroma_path: Path
    chroma_collection: str


def get_settings() -> Settings:
    chunk_size = int(os.getenv("CHUNK_SIZE", "800"))
    chunk_overlap = int(os.getenv("CHUNK_OVERLAP", "150"))
    if chunk_overlap >= chunk_size:
        raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")

    chroma_raw = os.getenv("CHROMA_PATH", "./chroma_db")
    chroma_path = Path(chroma_raw)
    if not chroma_path.is_absolute():
        chroma_path = ROOT / chroma_path

    return Settings(
        lm_studio_base_url=os.getenv("LM_STUDIO_BASE_URL", "http://localhost:1234/v1"),
        chat_model=os.getenv("LM_STUDIO_CHAT_MODEL", "google/gemma-4-e4b"),
        embedding_model=os.getenv(
            "LM_STUDIO_EMBEDDING_MODEL",
            "text-embedding-embeddinggemma-300m-qat-q8_0",
        ),
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        top_k=int(os.getenv("TOP_K", "4")),
        chroma_path=chroma_path,
        chroma_collection=os.getenv("CHROMA_COLLECTION", "local_rag"),
    )
