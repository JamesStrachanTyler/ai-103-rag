"""Orchestrate ingest and ask flows.

Learning focus: the pipeline is deliberately thin — it wires modules so you
can see the full RAG loop without a framework hiding the steps.

Pass ``verbose=True`` (or use ``cli.py --verbose``) to print each stage as it
runs: load → chunk → embed → store for ingest, and embed → retrieve → prompt
→ generate for ask.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .chunker import chunk_documents
from .config import Settings, get_settings
from .embedder import Embedder
from .llm import LLM
from .loader import load_path
from .prompt import build_messages
from .retriever import Retriever
from .store import RetrievedChunk, VectorStore
from .verbose import VerboseLogger


@dataclass
class IngestResult:
    documents: int
    chunks: int
    collection_total: int


@dataclass
class AskResult:
    question: str
    answer: str
    sources: list[RetrievedChunk]


class RAGPipeline:
    def __init__(
        self,
        settings: Settings | None = None,
        *,
        verbose: bool = False,
    ) -> None:
        self.log = VerboseLogger(verbose)
        self.log.banner("Verbose learning mode: startup + pipeline tracing on stderr.")
        self.log.startup("Loading settings from .env ...")
        self.settings = settings or get_settings()
        self.log.startup("Settings loaded.")
        self.log.kv(
            lm_studio_base_url=self.settings.lm_studio_base_url,
            embedding_model=self.settings.embedding_model,
            chat_model=self.settings.chat_model or "(empty — only needed for ask)",
            chroma_path=self.settings.chroma_path,
            chroma_collection=self.settings.chroma_collection,
        )

        self.log.startup("Creating LM Studio embedder client...")
        self.embedder = Embedder(self.settings)
        self.log.startup("Embedder ready.")

        self.log.startup("Initializing vector store (Chroma)...")
        self.store = VectorStore(self.settings, log=self.log)
        self.log.startup("Vector store ready.")

        self.retriever = Retriever(
            self.embedder,
            self.store,
            top_k=self.settings.top_k,
        )
        self._llm: LLM | None = None
        self.log.startup("Pipeline init complete — starting command stages.")

    @property
    def llm(self) -> LLM:
        # Lazy: ingest only needs embeddings; ask needs the chat model.
        if self._llm is None:
            self._llm = LLM(self.settings)
        return self._llm

    def ingest(self, path: Path, *, reset: bool = False) -> IngestResult:
        path = Path(path)

        if reset:
            self.log.step("Reset vector store")
            self.log.kv(
                collection=self.settings.chroma_collection,
                path=self.settings.chroma_path,
            )
            self.store.reset()
            self.log.info("Collection dropped and recreated (empty).")

        self.log.step("Load documents")
        self.log.kv(path=path.resolve())
        documents = load_path(path)
        self.log.info(f"Loaded {len(documents)} document(s):")
        for doc in documents:
            name = doc.metadata.get("filename", "unknown")
            self.log.info(f"  - {name} ({len(doc.text)} chars)")
            self.log.preview(f"    preview[{name}]", doc.text)

        self.log.step("Chunk documents")
        self.log.kv(
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        chunks = chunk_documents(
            documents,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        self.log.info(f"Produced {len(chunks)} chunk(s)")
        for chunk in chunks[:3]:
            name = chunk.metadata.get("filename", "unknown")
            index = chunk.metadata.get("chunk_index", "?")
            self.log.preview(f"chunk[{name}#{index}]", chunk.text)
        if len(chunks) > 3:
            self.log.info(f"  ... and {len(chunks) - 3} more chunk(s)")

        self.log.step("Embed chunks via LM Studio")
        self.log.kv(
            model=self.settings.embedding_model,
            base_url=self.settings.lm_studio_base_url,
            texts=len(chunks),
        )
        embeddings = self.embedder.embed_texts([c.text for c in chunks])
        if embeddings:
            self.log.kv(
                vectors=len(embeddings),
                dimensions=len(embeddings[0]),
            )
            self.log.info(
                f"First vector head: {[round(x, 4) for x in embeddings[0][:6]]} ..."
            )
        else:
            self.log.info("No embeddings produced (no chunks).")

        self.log.step("Store vectors in Chroma")
        self.log.kv(
            collection=self.settings.chroma_collection,
            path=self.settings.chroma_path,
        )
        added = self.store.add_chunks(chunks, embeddings)
        total = self.store.count()
        self.log.info(f"Upserted {added} chunk(s); collection now has {total}.")

        return IngestResult(
            documents=len(documents),
            chunks=added,
            collection_total=total,
        )

    def ask(self, question: str, *, top_k: int | None = None) -> AskResult:
        question = question.strip()
        if not question:
            raise ValueError("Question must not be empty")

        k = top_k if top_k is not None else self.settings.top_k

        self.log.step("Check vector store")
        count = self.store.count()
        self.log.kv(
            collection=self.settings.chroma_collection,
            chunks_indexed=count,
            path=self.settings.chroma_path,
        )
        if count == 0:
            raise RuntimeError(
                "Vector store is empty. Run `python cli.py ingest --path data/` first."
            )

        self.log.step("Embed question via LM Studio")
        self.log.kv(
            model=self.settings.embedding_model,
            base_url=self.settings.lm_studio_base_url,
        )
        self.log.preview("question", question)
        query_embedding = self.embedder.embed_query(question)
        self.log.kv(dimensions=len(query_embedding))
        self.log.info(
            f"Query vector head: {[round(x, 4) for x in query_embedding[:6]]} ..."
        )

        self.log.step("Retrieve top-k chunks")
        self.log.kv(top_k=k, metric="cosine distance (lower is closer)")
        sources = self.store.query(query_embedding, top_k=k)
        if not sources:
            self.log.info("No chunks retrieved.")
        for i, chunk in enumerate(sources, start=1):
            source = chunk.metadata.get("filename") or chunk.metadata.get("source")
            distance = (
                f"{chunk.distance:.4f}" if chunk.distance is not None else "n/a"
            )
            self.log.info(f"[{i}] {source} (distance={distance})")
            self.log.preview("    text", chunk.text)

        self.log.step("Build grounded prompt")
        messages = build_messages(question, sources)
        for message in messages:
            role = message["role"]
            content = message["content"]
            self.log.info(f"{role} message: {len(content)} chars")
            self.log.preview(f"{role} preview", content, limit=220)

        self.log.step("Generate answer via LM Studio chat")
        self.log.kv(
            model=self.settings.chat_model,
            base_url=self.settings.lm_studio_base_url,
        )
        answer = self.llm.chat(messages)
        self.log.info(f"Answer length: {len(answer)} chars")
        self.log.preview("answer", answer, limit=220)

        return AskResult(question=question, answer=answer, sources=sources)
