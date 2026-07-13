# Local RAG

A hands-on, **do-it-yourself** retrieval-augmented generation (RAG) project that runs entirely on your machine with [LM Studio](https://lmstudio.ai/).

Built as a learning project for AI study (including AI-103 concepts): every pipeline stage lives in a small, readable Python module — no LangChain or LlamaIndex orchestration.

**What this is:** a clear, local RAG loop you can inspect, tweak, and explain.

**What this isn’t:** a production framework, a hosted demo, or a black-box chain.

## Architecture

```mermaid
flowchart LR
  docs[data docs] --> load[loader]
  load --> chunk[chunker]
  chunk --> embed[embedder]
  embed --> store[Chroma]
  query[user query] --> qEmbed[embedder]
  qEmbed --> retrieve[retriever]
  store --> retrieve
  retrieve --> prompt[prompt builder]
  prompt --> chat[LM Studio chat]
  embed --> embApi[LM Studio embeddings]
  qEmbed --> embApi
  chat --> answer[CLI answer plus sources]
```

| Stage | Module | Role |
|-------|--------|------|
| Load | `src/loader.py` | Read `.txt` / `.md` / `.pdf` + source metadata |
| Chunk | `src/chunker.py` | Character windows with overlap |
| Embed | `src/embedder.py` | LM Studio `/v1/embeddings` (embedding-gemma) |
| Store | `src/store.py` | Persistent Chroma collection |
| Retrieve | `src/retriever.py` | Top-k similarity search |
| Prompt | `src/prompt.py` | Grounded system + context + question |
| Generate | `src/llm.py` | LM Studio `/v1/chat/completions` |
| Wire | `src/pipeline.py` | `ingest()` and `ask()` |

Deeper walkthrough: [docs/architecture.md](docs/architecture.md) · Study notes: [docs/learning-notes.md](docs/learning-notes.md)

## Prerequisites

- **Python 3.11+**
- **[LM Studio](https://lmstudio.ai/)** with:
  - An **embedding** model loaded — this project targets **embedding-gemma**
  - A **chat** model loaded for generation
  - Local server running (default `http://localhost:1234`)

Confirm models are visible:

```bash
curl http://localhost:1234/v1/models
```

Copy the exact embedding and chat model ids into `.env`.

> If your LM Studio build only serves one model at a time, load embedding-gemma for `ingest`, then make sure both embedding and chat models are available before `ask`.

## Quickstart

```bash
# 1. Clone and enter the repo
cd "Local RAG"

# 2. Create a virtualenv and install deps
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3. Configure
cp .env.example .env
# Edit .env — set LM_STUDIO_CHAT_MODEL and LM_STUDIO_EMBEDDING_MODEL

# 4. Start LM Studio server with embedding-gemma (+ chat model for ask)

# 5. Index the sample docs
python cli.py ingest --path data/ --reset

# 6. Ask a grounded question
python cli.py ask "Who maintains the thermocouples at Aurora?"
```

You should see an answer plus source excerpts from `data/`.

## CLI reference

### Ingest

```bash
python cli.py ingest --path data/
python cli.py ingest --path data/ --reset          # wipe collection first
python cli.py ingest --path path/to/file.pdf
python cli.py ingest --path data/ --reset --verbose  # step-by-step learning mode
```

Indexes documents into a persistent Chroma store under `CHROMA_PATH` (default `./chroma_db`).

### Ask

```bash
python cli.py ask "What is the Aurora thermal battery?"
python cli.py ask "What is Pixel?" --top-k 3
python cli.py ask "Who maintains the thermocouples?" --verbose
```

Embeds the question with embedding-gemma, retrieves top-k chunks, builds a grounded prompt, and calls your LM Studio chat model. Prints the answer and source previews.

### Verbose learning mode (`-v` / `--verbose`)

Prints each pipeline stage to stderr so you can watch data move:

- **startup:** config load → embedder client → Chroma open (with timings — this is often the slow pause)
- **ingest:** reset → load docs → chunk → embed → store  
- **ask:** check store → embed question → retrieve top-k → build prompt → generate  

Use this while studying — quieter default mode stays for normal runs.

Colours are used in the terminal when stderr is a TTY. Set `NO_COLOR=1` to disable, or `FORCE_COLOR=1` to force them.

## Configuration

Copy [`.env.example`](.env.example) → `.env`.

| Variable | Default | Meaning |
|----------|---------|---------|
| `LM_STUDIO_BASE_URL` | `http://localhost:1234/v1` | OpenAI-compatible base URL |
| `LM_STUDIO_CHAT_MODEL` | _(required)_ | Chat model id from `/v1/models` |
| `LM_STUDIO_EMBEDDING_MODEL` | embedding-gemma id example | Embedding model id |
| `CHUNK_SIZE` | `800` | Characters per chunk |
| `CHUNK_OVERLAP` | `150` | Overlap between chunks |
| `TOP_K` | `4` | Chunks retrieved per question |
| `CHROMA_PATH` | `./chroma_db` | Persistent vector DB directory |
| `CHROMA_COLLECTION` | `local_rag` | Collection name |

Re-run `ingest --reset` after changing the embedding model — vectors from different models are not comparable.

## Project layout

```
.
├── cli.py                 # ingest | ask entrypoint
├── requirements.txt
├── .env.example
├── LICENSE
├── data/                  # sample corpus (+ drop your own docs here)
├── docs/
│   ├── architecture.md
│   └── learning-notes.md
└── src/
    ├── config.py
    ├── loader.py
    ├── chunker.py
    ├── embedder.py
    ├── store.py
    ├── retriever.py
    ├── prompt.py
    ├── llm.py
    └── pipeline.py
```

## How to learn from this

1. Read [docs/learning-notes.md](docs/learning-notes.md) for concept → module mapping.
2. Change `CHUNK_SIZE` / `TOP_K` and re-ingest; compare answers and source lists.
3. Open each `src/*.py` file — module docstrings state the learning intent in a few lines.
4. Swap the chat model in LM Studio without changing embedding code (and vice versa).

## Troubleshooting

| Symptom | What to check |
|---------|----------------|
| `Connection error` / request failed | LM Studio server running? URL match `.env`? |
| Wrong / empty model id | `curl localhost:1234/v1/models` and paste exact ids into `.env` |
| `Vector store is empty` | Run `python cli.py ingest --path data/` first |
| Odd retrieval after model swap | `ingest --reset` with the new embedding model |
| Chat fails but ingest works | Chat model loaded and `LM_STUDIO_CHAT_MODEL` set? |
| PDF yields little text | Scanned PDFs need OCR; this loader extracts embedded text only |

## Roadmap

Ideas for later study iterations (not in v1):

- Simple Streamlit/Gradio chat UI
- Token-aware chunking and metadata filters
- FAISS backend comparison
- Side-by-side embedding-gemma vs a local sentence-transformers model
- Lightweight retrieval evaluation notebook

## License

MIT — see [LICENSE](LICENSE).
