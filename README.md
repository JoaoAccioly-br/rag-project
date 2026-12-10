# Asynchronous RAG & Agentic RAG Platform

[![CI](https://github.com/JoaoAccioly-br/rag-project/actions/workflows/ci.yml/badge.svg)](https://github.com/JoaoAccioly-br/rag-project/actions/workflows/ci.yml)

A production-oriented backend for an intelligent knowledge base built with **FastAPI**, **PostgreSQL (`pgvector` + Full-Text Search)**, **Redis + ARQ**, **LangChain (LCEL)**, and **LangGraph**.

Users upload PDF and Markdown documents, which are deduplicated, chunked, embedded locally via **Ollama**, and indexed asynchronously in the background. Questions are answered with **strictly grounded inline citations** (file, page, excerpt, and retriever scores) across three query modes: **Standard JSON (`/ask`)**, **Token-by-Token SSE Streaming (`/ask/stream`)**, and **Self-Correcting Agentic RAG (`/ask/agent`)**.

---

## Architecture

```mermaid
flowchart TB
    subgraph Client
        U[Client / UI / curl]
    end

    subgraph Ingestion["Async Ingestion Pipeline (202 Accepted)"]
        API_UP["POST /documents<br/>SHA-256 Dedup + Save"]
        Q[("Redis<br/>ARQ Job Queue")]
        W["ARQ Worker + Cron Sweeper<br/>Retries & Stuck-Job Recovery"]
        OLL_ING["Ollama<br/>Batch Embeddings"]
    end

    subgraph Storage["Data & Cache Layer"]
        PG[("PostgreSQL 16<br/>pgvector HNSW + tsvector GIN")]
        RC[("Redis<br/>Semantic Cache + rag:corpus_version")]
    end

    subgraph Query["Online Query & Agentic Pipeline"]
        API_ASK["POST /ask | /ask/stream | /ask/agent"]
        SC["Semantic Cache Lookup<br/>Scoped by corpus_version & doc_ids"]
        HS["Hybrid Search<br/>pgvector Cosine + Accent-Insensitive FTS + RRF"]
        LG["LangGraph State Machine<br/>Retrieve -> Grade -> Rewrite / Generate / Abstain"]
        LLM["Google Gemini<br/>Structured Output / SSE Stream"]
    end

    U -->|Upload PDF/MD| API_UP
    API_UP -->|PENDING row| PG
    API_UP -->|Enqueue job| Q
    Q --> W
    W -->|Extract + Chunk| OLL_ING
    W -->|Atomic TX: chunks + READY| PG
    W -->|INCR corpus_version| RC

    U -->|Question| API_ASK
    API_ASK --> SC
    SC -->|HIT: X-Cache HIT| U
    SC -->|MISS: reuse query vector| HS
    HS <--> PG
    HS --> LG
    LG <--> LLM
    LG -->|Store under pinned corpus_version| RC
    LG -->|Grounded Answer + Citations + Trace| U
```

---

## Key Engineering Highlights

- **Asynchronous Ingestion & Resilience:** Non-blocking `POST /documents` (`202 Accepted`), SHA-256 content deduplication (`409 Conflict` with automatic retry for `FAILED` uploads and concurrency-race cleanup), progressive ARQ worker backoff for transient errors, fast-fail on permanent errors, and a periodic cron sweeper (`recover_stuck_documents`) recovering orphaned `PENDING` / `PROCESSING` jobs.
- **Multilingual Hybrid Search (RRF):** Combines `pgvector` HNSW cosine similarity with accent-insensitive PostgreSQL Full-Text Search (`unaccent` + `GIN` index + OR-relaxed `plainto_tsquery`) merged via **Reciprocal Rank Fusion**, with optional `document_ids` scoping and `READY`-only isolation.
- **Anti-Hallucination Guardrails:** Enforces Pydantic Structured Output (`GroundedAnswer`) plus deterministic backend validation that strips out-of-range citation indices and automatically falls back to explicit abstention whenever no valid evidence is cited (applied across both `/ask` and `/ask/stream`).
- **Semantic Cache with O(1) Invalidation:** Scoped by `(corpus_version, pipeline, search_mode, top_k, model_fingerprint, sorted document_ids)` in Redis with vectorized NumPy cosine similarity. Increments `rag:corpus_version` on document `READY` and `DELETE` for instant O(1) invalidation, pins `store()` to the pre-retrieval snapshot version to prevent in-flight stale cache poisoning, reuses a single query embedding on cache misses, and fails open if Redis is unavailable.
- **SSE Token Streaming (`POST /ask/stream`):** Emits structured `metadata` → `token` → `done` (or `error`) Server-Sent Events with proxy-safe headers (`Cache-Control: no-cache`, `X-Accel-Buffering: no`) and post-stream citation verification.
- **Self-Correcting Agentic RAG (`POST /ask/agent`):** Explicit **LangGraph** state machine (`hybrid_retriever` → `relevance_grader` → conditional `query_rewriter` / `grounded_generator` / `abstain`) with bounded retries (`AGENT_MAX_RETRIES=2`), wall-clock timeout guardrail (`AGENT_TIMEOUT_SECONDS=30`), and per-node execution telemetry (`visited_nodes`, `step_latencies`, `queries_tried`, `rewrites_performed`).
- **Provider Decoupling (Multi-LLM):** Embeddings and LLM providers are isolated behind LangChain abstract interfaces in [`app/core/providers.py`](app/core/providers.py), supporting **Google Gemini** (`gemini`), **OpenAI & OpenAI-compatible APIs** (`openai` + optional `OPENAI_BASE_URL` for OpenRouter/Groq/Mistral/vLLM), and **100% local Ollama** (`ollama`, zero API keys) via one-line `.env` configuration.
- **Zero-Build Inspector UI (`/ui`):** Lightweight single-page workbench served directly by FastAPI ([`app/static/`](app/static/)) to upload documents, watch live `PENDING → PROCESSING → READY` polling, scope queries to specific `document_ids`, stream SSE tokens with TTFT/latency, inspect `X-Cache` hits & retriever scores, click inline `[n]` citations, and visualize LangGraph `agent_trace` execution steps.

---

## Tech Stack

| Layer | Technology |
|---|---|
| **API & Validation** | FastAPI (async), Pydantic v2, `pydantic-settings` |
| **AI Orchestration** | LangChain (`langchain-core`, `langchain-text-splitters`, `langchain-google-genai`, `langchain-openai`, `langchain-ollama`), **LangGraph** |
| **PDF & Text Extraction** | `pymupdf` (direct lightweight loader, no `langchain-community`) |
| **Database & Search** | PostgreSQL 16 (`pgvector` HNSW + `unaccent` `tsvector` GIN), SQLAlchemy 2.0 (async `psycopg`), Alembic |
| **Queue & Semantic Cache** | Redis 7, ARQ (async worker + cron), NumPy |
| **Models (Pluggable)** | Local Ollama embeddings (`embeddinggemma-2:270m`, 768d) + pluggable LLM (`gemini`, `openai`/OpenAI-compatible, or local `ollama`) |
| **Tooling, CI & Deploy** | `uv`, `ruff`, `pytest`, `pytest-asyncio`, `httpx`, multi-stage Docker, Docker Compose, GitHub Actions CI |

---

## Quickstart

### Prerequisites
- Docker & Docker Compose
- One of:
  - A [Google Gemini API key](https://aistudio.google.com/apikey) (`LLM_PROVIDER=gemini`, default), **or**
  - An OpenAI / OpenRouter / Groq / vLLM key (`LLM_PROVIDER=openai` + optional `OPENAI_BASE_URL`), **or**
  - **No API key at all** (`LLM_PROVIDER=ollama` + e.g. `LLM_MODEL=qwen2.5:3b` for 100% local execution via Docker Ollama)
- *(Local dev only)* Python 3.12+ and [`uv`](https://docs.astral.sh/uv/)

### Option A: Full Containerized Stack (Recommended)
Run PostgreSQL (`pgvector`), Redis, Ollama, Alembic migrations, FastAPI, and the ARQ worker with a single command:

```bash
cp .env.example .env
# Edit .env to configure your LLM provider:
#   Gemini (default): GOOGLE_API_KEY=...
#   OpenAI / OpenRouter / Groq / vLLM: LLM_PROVIDER=openai, LLM_MODEL=gpt-4o-mini, OPENAI_API_KEY=...
#   100% Local (no key): LLM_PROVIDER=ollama, LLM_MODEL=qwen2.5:3b

docker compose up -d --build
```

- Inspector UI: `http://localhost:8000/ui` (or `http://localhost:8000/`)
- Swagger UI: `http://localhost:8000/docs`
- Readiness probe: `curl http://localhost:8000/health`
- First startup pulls `embeddinggemma-2:270m` (and `LLM_MODEL` automatically if `LLM_PROVIDER=ollama`) into the `ollama_data` volume (watch progress with `docker compose logs -f ollama-pull`).

### Option B: Local Development (Hot Reload)
Run only the backing infrastructure in Docker and start the API and worker locally with `uv`:

```bash
cp .env.example .env
# Edit .env and set GOOGLE_API_KEY=...

uv sync
docker compose up -d postgres redis ollama ollama-pull
uv run alembic upgrade head

# Terminal 1: FastAPI server with hot reload (http://localhost:8000/docs)
uv run uvicorn app.main:app --reload

# Terminal 2: ARQ async ingestion worker + stuck-job recovery cron
uv run arq app.workers.arq_worker.WorkerSettings
```

---

## API Reference

| Method & Path | Description |
|---|---|
| `GET /health` | Readiness probe checking PostgreSQL and Redis (`200 OK` or `503 Service Unavailable`) |
| `POST /documents` | Upload `.pdf` or `.md`; SHA-256 deduplication (`409` on duplicate), enqueues ARQ job (`202 Accepted`) |
| `GET /documents` | List all documents and their indexed chunk counts |
| `GET /documents/{id}/status` | Poll background ingestion status (`PENDING`, `PROCESSING`, `READY`, `FAILED`) and `chunk_count` |
| `DELETE /documents/{id}` | Delete DB row + chunks (cascade), unlink file from disk, and increment `rag:corpus_version` (`204`) |
| `POST /ask` | Grounded JSON answer + verified citations (`X-Cache: HIT \| MISS \| BYPASS`) |
| `POST /ask/stream` | Token-by-token Server-Sent Events (`metadata`, `token`, `done`, `error`) + semantic cache |
| `POST /ask/agent` | LangGraph self-correcting Agentic RAG returning answer, citations, and `agent_trace` telemetry |

### Example Requests

```bash
# 1. Upload the included fictional product manual (returns 202 Accepted)
curl -i -X POST http://localhost:8000/documents \
  -F "file=@playground/sample_docs/aurora_x2_manual.md"

# 2. Ask with Hybrid Search + Semantic Cache
curl -i -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What causes error E04 and how do I fix it?", "top_k": 5, "search_mode": "hybrid"}'

# 3. Stream answer tokens over SSE
curl -N -i -X POST http://localhost:8000/ask/stream \
  -H "Content-Type: application/json" \
  -d '{"question": "How long is the warranty on the Aurora X2?"}'

# 4. Run Self-Correcting Agentic RAG (LangGraph) with execution trace
curl -s -X POST http://localhost:8000/ask/agent \
  -H "Content-Type: application/json" \
  -d '{
    "question": "My machine locked me out from brewing after ignoring a maintenance alert — why?",
    "max_retries": 2
  }' | python3 -m json.tool
```

---

## Quantitative Evaluations (`evals/`)

The [`evals/`](evals/) suite benchmarks the platform against a 2-document fictional technical corpus ([`aurora_x2_manual.md`](playground/sample_docs/aurora_x2_manual.md) + [`lumetta_service_bulletin.md`](evals/corpus/lumetta_service_bulletin.md)) so correct answers can only come from retrieval, never LLM prior knowledge.

### Run the Benchmarks
```bash
# 1. Retrieval Quality (Vector-only vs. FTS-only vs. Hybrid RRF) + Redis Semantic Cache
#    Runs locally at $0 Gemini cost; pass `--with-llm` to include live Gemini latency in cache timing
uv run python -m evals.eval_retrieval --output evals/retrieval_report.json

# 2. Linear RAG vs. Agentic RAG (LangGraph) on ambiguous queries & out-of-scope abstention traps
uv run python -m evals.eval_agent --output evals/agent_report.json
```

### Benchmark Results (`aurora_x2_rag_eval_v1`)

Measured locally against Dockerized PostgreSQL 16 (`pgvector`), Redis 7, and Ollama (`embeddinggemma-2:270m`, 768d) with `gemini-3.5-flash-lite` (`top_k=5`, `SEMANTIC_CACHE_THRESHOLD=0.92`, `AGENT_MAX_RETRIES=2`).

#### 1. Retrieval Quality: Vector-only vs. FTS-only vs. Hybrid RRF (18 cases)

| Search Mode | Recall@1 | Recall@3 | Recall@5 | MRR@5 | Mean Latency (ms) | P95 Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Vector-only (`pgvector`) | 88.9% | 94.4% | 100.0% | 0.928 | 48.4 | 54.4 |
| FTS-only (`tsvector`) | 66.7% | 83.3% | 88.9% | 0.755 | 4.4 | 5.7 |
| **Hybrid RRF (`pgvector` + `tsvector`)** | 77.8% | 94.4% | 100.0% | 0.866 | 56.0 | 61.7 |

<details>
<summary>Recall@5 by Question Category</summary>

| Category | Vector | FTS | Hybrid RRF |
|---|---:|---:|---:|
| `exact_code` | 100.0% | 100.0% | 100.0% |
| `sku_lookup` | 100.0% | 100.0% | 100.0% |
| `semantic_paraphrase` | 100.0% | 75.0% | 100.0% |
| `procedural` | 100.0% | 75.0% | 100.0% |
| `multilingual` | 100.0% | 100.0% | 100.0% |

</details>

#### 2. Semantic Cache: Cache Miss vs. Cache Hit (`--with-llm`, 6 pairs)

| Path | Mean Latency (ms) | Notes |
|---|---:|---|
| **Cache Miss** (Cold query) | 1068.0 | Embed + PostgreSQL Hybrid RRF + Gemini LLM + Redis store |
| **Cache Hit** (Paraphrased query) | 39.9 | Embed + Redis cosine lookup (`threshold=0.92`, avg sim `0.9456`) |

- **Speedup:** `26.8x` faster on semantic cache hit (`1068.0 ms` → `39.9 ms`)
- **Paraphrase Hit Rate:** `66.7%` (4/6 pairs matched above `0.92`)
- **Negative-Control False-Positive Rate:** `0.0%` (zero cross-topic false hits)
- **O(1) `corpus_version` Invalidation:** `PASS`

#### 3. Linear RAG vs. Agentic RAG (LangGraph, 8 cases: 5 answerable + 3 out-of-scope)

| Pipeline | Answerable Acc. | Abstention Acc. | Overall Acc. | Avg Attempts | Avg Rewrites | Mean Latency (ms) | P95 Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Linear RAG (Hybrid) | 100.0% | 100.0% | 100.0% | 1.00 | 0.00 | 3975.5 | 24988.5 |
| **Agentic RAG (LangGraph)** | 100.0% | 100.0% | 100.0% | 1.75 | 0.75 | 6811.1 | 22938.5 |

<details>
<summary>Per-Case LangGraph Execution Traces</summary>

| Case | Category | Answerable | Passed | Rewrites | Latency (ms) | Visited Nodes |
|---|---|---:|---:|---:|---:|---|
| `agent-01` | `ambiguous_troubleshooting` | Yes | PASS | 0 | 3066.4 | `hybrid_retriever -> relevance_grader -> grounded_generator` |
| `agent-02` | `ambiguous_troubleshooting` | Yes | PASS | 0 | 1843.5 | `hybrid_retriever -> relevance_grader -> grounded_generator` |
| `agent-03` | `cross_lingual_indirect` | Yes | PASS | 0 | 1843.5 | `hybrid_retriever -> relevance_grader -> grounded_generator` |
| `agent-04` | `procedural_indirect` | Yes | PASS | 0 | 13618.1 | `hybrid_retriever -> relevance_grader -> grounded_generator` |
| `agent-05` | `ambiguous_troubleshooting` | Yes | PASS | 0 | 1858.4 | `hybrid_retriever -> relevance_grader -> grounded_generator` |
| `agent-06` | `out_of_scope` | No | PASS | 2 | 4405.0 | `hybrid_retriever -> relevance_grader -> query_rewriter -> hybrid_retriever -> relevance_grader -> query_rewriter -> hybrid_retriever -> relevance_grader -> abstain` |
| `agent-07` | `out_of_scope` | No | PASS | 2 | 4915.8 | `hybrid_retriever -> relevance_grader -> query_rewriter -> hybrid_retriever -> relevance_grader -> query_rewriter -> hybrid_retriever -> relevance_grader -> abstain` |
| `agent-08` | `out_of_scope` | No | PASS | 2 | 22938.5 | `hybrid_retriever -> relevance_grader -> query_rewriter -> hybrid_retriever -> relevance_grader -> query_rewriter -> hybrid_retriever -> relevance_grader -> abstain` |

</details>

**Key Takeaways:**
- **Hybrid RRF as a retrieval safety net:** FTS-only missed `25%` of paraphrased and procedural queries, while Vector-only dropped a multilingual case (`ret-18`) to rank 5 where FTS ranked it `#1`; Hybrid RRF achieved `100% Recall@5` across all categories at only `+7.6 ms` overhead over vector-only. (Equal-weight RRF slightly lowers `MRR@5` vs. vector-only on this small 2-document corpus when FTS misses—a clear motivation for weighted RRF or cross-encoder reranking at larger corpus scales.)
- **Conservative semantic caching:** At `threshold=0.92`, cache hits deliver a `26.8x` latency reduction and `$0` LLM cost with `0.0%` false positives, prioritizing factual safety over maximizing hit rate (`66.7%`).
- **Linear vs. Agentic trade-off:** Both pipelines reached `100%` grounded accuracy and `100%` abstention accuracy with zero hallucinations. Agentic RAG adds explicit relevance grading and bounded query rewriting on unanswerable queries (`2` rewrites → `abstain`) at higher latency (`~1.8–3.0s` typical on 1-pass vs. `~1.0s` linear, excluding occasional upstream LLM API tail spikes reflected in P95).

---

## Testing, Code Quality & CI

```bash
# Fast offline unit & regression test suite (110 tests, $0 API cost, no Docker required)
uv run pytest -m "not integration"

# Live integration suite against Docker PostgreSQL (pgvector + FTS) and Redis (8 tests)
uv run pytest -m integration

# Linter
uv run ruff check .
```

### Continuous Integration ([`.github/workflows/ci.yml`](.github/workflows/ci.yml))
Every push and pull request runs three parallel GitHub Actions jobs at `$0` external API cost:
1. **Lint & Unit Tests:** `ruff check .` + all 110 offline unit/regression tests.
2. **Integration Tests:** Spins up real `pgvector/pgvector:pg16` and `redis:7-alpine` service containers, applies `alembic upgrade head`, and runs the full live integration suite.
3. **Docker Build & Smoke Check:** Validates `docker-compose.yml`, builds the multi-stage production image, and verifies container imports run as a non-root user.

---

## Project Structure

```text
.
├── .github/workflows/ci.yml        # GitHub Actions CI (lint, unit, pgvector+Redis integration, Docker)
├── Dockerfile                      # Multi-stage uv + Python 3.12 non-root runtime image
├── .dockerignore                   # Keeps tests, docs, evals, and .env out of the Docker build context
├── docker-compose.yml              # Full stack: Postgres (pgvector), Redis, Ollama, Migrate, API, ARQ Worker
├── .env.example                    # Typed configuration template
├── pyproject.toml                  # Dependencies & Ruff/Pytest settings
├── alembic/                        # Database migrations (tables, pgvector HNSW, FTS GIN, file_hash)
├── playground/                     # Phase 0 single-file in-memory RAG + sample manual
├── app/
│   ├── main.py                     # FastAPI app factory & resource lifespan
│   ├── core/
│   │   ├── config.py               # pydantic-settings configuration
│   │   ├── database.py             # Async SQLAlchemy engine & session dependency
│   │   ├── providers.py            # Decoupled Embeddings/LLM factories & model prefixes
│   │   └── redis.py                # Async Redis client, corpus_version & ARQ queue wrapper
│   ├── models/
│   │   ├── db.py                   # SQLAlchemy ORM models (`documents`, `document_chunks`)
│   │   └── schemas.py              # Pydantic v2 HTTP & telemetry schemas
│   ├── api/routes/
│   │   ├── health.py               # GET /health
│   │   ├── documents.py            # Upload, list, status polling & deletion
│   │   ├── chat.py                 # POST /ask, POST /ask/stream (SSE), POST /ask/agent
│   │   └── ui.py                   # GET /, /ui, /ui/info (serves Inspector workbench)
│   ├── static/                     # Zero-build Inspector UI (index.html, styles.css, app.js)
│   ├── services/
│   │   ├── ingestion.py            # SHA-256 dedup, PyMuPDF loader, chunking, batch embeddings
│   │   ├── retrieval.py            # pgvector, accent-insensitive FTS & Reciprocal Rank Fusion
│   │   ├── rag_chain.py            # LCEL Structured Output, streaming & anti-hallucination guardrails
│   │   ├── cache.py                # Redis Semantic Cache with O(1) corpus_version invalidation
│   │   └── agent_graph.py          # LangGraph self-correcting Agentic RAG state machine
│   └── workers/
│       └── arq_worker.py           # Async ingestion job, retries & stuck-document recovery cron
├── evals/
│   ├── corpus/                     # Companion technical bulletin for retrieval benchmarks
│   ├── dataset.json                # Labeled retrieval, cache-pair & agentic eval cases
│   ├── eval_retrieval.py           # Recall@K, MRR@K & Cache Miss vs. Hit benchmark
│   └── eval_agent.py               # Linear RAG vs. Agentic RAG (LangGraph) benchmark
└── tests/                          # 110 offline unit/regression tests + 8 live integration tests
```
