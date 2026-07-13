"""Load documents from disk into simple `Document` objects.

Learning focus: ingestion is just reading bytes → text + metadata. Metadata
(especially source path) is what lets you cite answers later.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from pypdf import PdfReader

SUPPORTED_SUFFIXES = {".txt", ".md", ".markdown", ".pdf"}


@dataclass
class Document:
    text: str
    metadata: dict[str, str] = field(default_factory=dict)


def _read_text_file(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _read_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    pages: list[str] = []
    for page in reader.pages:
        pages.append(page.extract_text() or "")
    return "\n".join(pages)


def load_file(path: Path) -> Document:
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError(f"Unsupported file type: {path}")

    if suffix == ".pdf":
        text = _read_pdf(path)
    else:
        text = _read_text_file(path)

    text = text.strip()
    if not text:
        raise ValueError(f"No extractable text in: {path}")

    return Document(
        text=text,
        metadata={
            "source": str(path.resolve()),
            "filename": path.name,
            "suffix": suffix,
        },
    )


def load_path(path: Path) -> list[Document]:
    """Load a single file or all supported files under a directory."""
    path = path.resolve()
    if path.is_file():
        return [load_file(path)]

    if not path.is_dir():
        raise FileNotFoundError(f"Path not found: {path}")

    documents: list[Document] = []
    for file_path in sorted(path.rglob("*")):
        if not file_path.is_file():
            continue
        if file_path.name.startswith("."):
            continue
        if file_path.name.upper() == "README.MD":
            # Skip the data/README.md helper file
            continue
        if file_path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        documents.append(load_file(file_path))

    if not documents:
        raise ValueError(f"No supported documents found under: {path}")

    return documents
