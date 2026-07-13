# Architecture

This project implements a classic RAG loop with small, explicit modules. The goal is readability for study — not framework abstraction.

## Two flows

### Ingest

```text
files → loader → chunker → embedder (LM Studio) → Chroma (persistent)
```

1. **`loader`** reads `.txt`, `.md`, and `.pdf` files into `Document(text, metadata)`.
2. **`chunker`** splits text into overlapping character windows (`CHUNK_SIZE` / `CHUNK_OVERLAP`).
3. **`embedder`** calls LM Studio `POST /v1/embeddings` with **embedding-gemma**.
4. **`store`** upserts `(id, embedding, document, metadata)` into a Chroma collection on disk.

Ingest does **not** require a chat model — only the embedding endpoint.

### Ask

```text
question → embedder → retriever → prompt → llm (LM Studio chat) → answer + sources
```

1. Embed the question with the **same** embedding model used at ingest time.
2. Query Chroma for the top-k nearest chunks (cosine space).
3. Build a grounded chat prompt (`prompt.py`) that includes excerpt headers (filename + distance).
4. Call LM Studio `POST /v1/chat/completions`.
5. Return the model answer plus the retrieved chunks for inspection.

## Module map

| File | Responsibility |
|------|----------------|
| [`src/config.py`](../src/config.py) | Load `.env` into a frozen `Settings` object |
| [`src/loader.py`](../src/loader.py) | Filesystem → `Document` list |
| [`src/chunker.py`](../src/chunker.py) | Documents → overlapping `Chunk` list |
| [`src/embedder.py`](../src/embedder.py) | Texts → vectors via LM Studio |
| [`src/store.py`](../src/store.py) | Chroma persistence + similarity query |
| [`src/retriever.py`](../src/retriever.py) | Query string → top-k `RetrievedChunk`s |
| [`src/prompt.py`](../src/prompt.py) | Chunks + question → chat messages |
| [`src/llm.py`](../src/llm.py) | Chat messages → completion text |
| [`src/pipeline.py`](../src/pipeline.py) | `ingest()` / `ask()` orchestration |
| [`src/verbose.py`](../src/verbose.py) | Step logger used by `--verbose` learning mode |
| [`cli.py`](../cli.py) | Argparse UX over the pipeline (`-v` / `--verbose`) |

## Why LM Studio for both roles

Chat and embeddings share the OpenAI-compatible client pattern:

- Same `base_url` (`LM_STUDIO_BASE_URL`)
- Different model ids (`LM_STUDIO_CHAT_MODEL` vs `LM_STUDIO_EMBEDDING_MODEL`)
- Different endpoints (`/chat/completions` vs `/embeddings`)

That split is intentional for learning: you see that “local inference” is not one model — generation and retrieval representations are separate concerns.

## Why Chroma

Chroma gives a small persistent store with minimal ceremony. For study, that means:

- Re-run `ask` without re-embedding every time
- Inspect collection size after ingest
- Reset cleanly with `cli.py ingest --reset`

You could swap this for FAISS later; the pipeline boundary is `VectorStore.add_chunks` / `query`.

## Chunk identity

Each chunk id is `{absolute_source_path}::{chunk_index}`. Upserts replace prior chunks for the same source+index, which keeps re-ingests of the same files tidy.

## Prompt grounding

The system prompt instructs the model to stick to provided excerpts and admit gaps. Source filenames are included in context headers so answers can cite them without a separate citation engine.

## Out of scope (v1)

- Hybrid lexical + dense search
- Rerankers
- Agents / tools
- UI
- Automated evaluation harness
