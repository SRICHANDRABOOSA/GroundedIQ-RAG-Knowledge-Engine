# GroundedIQ — RAG Knowledge Engine

Production-style grounded RAG for internal documents: hybrid dense + BM25 search, a rerank layer, citation-enforcing answers, streaming SSE, and an offline eval suite.

Local-first. Hashed n-gram embeddings and extractive answers work with no API keys. Point `.env` at Ollama (`nomic-embed-text` + `qwen2.5:7b`) or swap the same OpenAI-compatible client to Groq / OpenAI.

## Why this exists

Most freelance “RAG” repos stop at `Chroma + stuff documents into a prompt`. Clients pay for:

- retrieval that still works when the query and the document do not share an embedding neighborhood
- answers that refuse to invent SLAs and dollar amounts
- citations a reviewer can click
- numbers from an eval set, not a vibe check

## Architecture

```mermaid
flowchart LR
  Docs[Markdown / uploaded text] --> Chunk[Boundary-aware chunker]
  Chunk --> Embed[Ollama or hashed n-grams]
  Embed --> Store[SQLite or pgvector]
  Q[Question] --> Hybrid[Dense + BM25]
  Store --> Hybrid
  Hybrid --> Rerank[FlashRank or lexical rerank]
  Rerank --> Gen[Streaming generator]
  Gen --> SSE[SSE + citation cards]
  Evals[evals/run_evals.py] --> Store
```

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
mkdir -p data
uvicorn api.main:app --reload --app-dir src
```

Ingest the Northline sample corpus and ask a question:

```bash
curl -s -X POST http://127.0.0.1:8000/ingest/corpus
curl -s http://127.0.0.1:8000/query/sync \
  -H 'Content-Type: application/json' \
  -d '{"question":"What is the refund window for unused prepaid freight credit?","stream":false}'
```

Open `http://127.0.0.1:8000` for a small streaming demo UI.

Optional local models:

```bash
ollama pull nomic-embed-text
ollama pull qwen2.5:7b
```

Postgres + pgvector:

```bash
cp .env.example .env
# set VECTOR_BACKEND=pgvector in .env
docker compose up --build
```

## Evals

```bash
python evals/run_evals.py --offline
```

Writes CSV + Markdown under `evals/benchmark_results/`. A checked-in baseline lives at [`evals/benchmark_results/baseline.md`](evals/benchmark_results/baseline.md).

- **Faithfulness** — what share of answer sentences are supported by retrieved context (refusals score 1.0)
- **Context recall@4** — was a gold source in the top 4 chunks?
- **Context precision@4** — what share of the top 4 chunks are gold sources?
- **Answer token F1** — overlap with the ground-truth answer

The `--offline` path is what CI runs. Install `.[evals]` and add an OpenAI key if you want a RAGAS comparison run later; the repo is useful without that.

## API

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/` | Streaming demo UI |
| `GET` | `/health` | Liveness + indexed docs |
| `POST` | `/ingest` | Upload a UTF-8 document |
| `POST` | `/ingest/corpus` | Index `docs/*.md` |
| `POST` | `/query` | SSE tokens + citations |
| `POST` | `/query/sync` | JSON answer for tests and scripts |

## What a client typically asks to customize

- Swap the sample Northline corpus for their handbook / contracts / runbooks
- Turn on pgvector in staging
- Add document versioning and a “source of truth” toggle
- Wire SSO in front of `/query`
- Replace the demo UI with their existing chat shell

## Tests

```bash
pytest -q
```

## License

MIT
