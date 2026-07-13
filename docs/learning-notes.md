# Learning notes

Use this file as a study companion while you read and modify the code. Concepts map to modules so you can connect theory to something runnable.

## Concept → module

| Concept | Where to look | Experiment |
|---------|---------------|------------|
| Document ingestion & metadata | `src/loader.py` | Add a PDF; check `source` / `filename` on retrieved chunks |
| Chunking tradeoffs | `src/chunker.py`, `CHUNK_SIZE`, `CHUNK_OVERLAP` | Halve chunk size, `--reset` ingest, compare sources |
| Dense embeddings | `src/embedder.py` | Watch LM Studio while ingesting; note batching |
| Vector similarity search | `src/store.py`, `src/retriever.py` | Change `TOP_K`; observe which excerpts appear |
| Grounded prompting | `src/prompt.py` | Temporarily weaken the system prompt; watch hallucinations |
| Local LLM inference | `src/llm.py` | Swap chat models in LM Studio; keep embeddings fixed |
| End-to-end RAG loop | `src/pipeline.py`, `cli.py` | Trace one `ask` call through each step |

## Why DIY (no LangChain / LlamaIndex)?

Frameworks are great in production. For learning RAG itself, a thin pipeline makes the stages obvious:

1. You always know *where* context came from.
2. Failures surface in a specific module (embed vs retrieve vs generate).
3. Knobs live in `.env`, not buried in chain constructors.

Once the loop is clear, adopting a framework later is much easier — you already know what it is abstracting.

## Suggested study path

1. **Run the sample corpus** (`data/aurora_*.md`) with the Quickstart in the README.
2. Re-run with **`--verbose`** to watch each stage:
   ```bash
   python cli.py ingest --path data/ --reset --verbose
   python cli.py ask "Who maintains the thermocouples at Aurora?" --verbose
   ```
   Trace load → chunk → embed → store on ingest, then embed → retrieve → prompt → generate on ask.
3. Ask questions that *are* and *are not* in the docs. Compare how the model behaves when context is missing.
4. Change **one** knob at a time (`CHUNK_SIZE`, then `TOP_K`, then the system prompt).
5. Drop in your own study notes (Markdown) and re-ingest with `--reset`.
6. Read [architecture.md](architecture.md) and sketch the ingest vs ask flows from memory.

## Sample questions for the Aurora corpus

- Who is the director of energy systems?
- What temperature range does the thermal battery use when idle?
- Which sensor indicates fan bearing wear?
- What is Pixel, and where does it live?
- What should happen within one hour of a battery discharge?

## Honest limitations of v1

- **Character chunking** ignores token boundaries and sentence structure.
- **No hybrid search** — pure dense retrieval can miss exact identifiers if embeddings are weak for that query.
- **No reranking** — top-k order is whatever Chroma returns from cosine distance.
- **PDF text only** — scanned pages without a text layer will look empty.
- **Model coupling** — if you change embedding-gemma for another embedding model, old vectors are invalid; re-ingest.
- **Single-node local** — this is a study stack, not a multi-tenant service.

## AI-103 mental model (brief)

When you explain RAG in an exam or interview setting, this repo supports a clean story:

1. **Index time:** chunk documents → embed → store vectors.
2. **Query time:** embed question → retrieve neighbors → inject into prompt → generate.
3. **Grounding:** the generator is constrained by retrieved context; citations come from chunk metadata.

If you can walk through `pipeline.py` aloud, you can walk through RAG.
