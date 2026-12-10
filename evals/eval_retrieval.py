"""Quantitative RAG Evaluation Suite (Phase 4).

Measures and compares:
  1. Retrieval Quality: **Vector-only** vs. **FTS-only** vs. **Hybrid RRF** on:
     - Recall@1, Recall@3, Recall@5 (configurable via `--top-k`)
     - MRR@K (Mean Reciprocal Rank)
     - Mean retrieval latency (ms)
     - Per-category breakdown (`exact_code`, `sku_lookup`, `semantic_paraphrase`,
       `procedural`, `multilingual`)
  2. Semantic Cache Performance: **Cache Miss** vs. **Cache Hit** on:
     - Paraphrase hit rate & average cosine similarity
     - Negative-control false-positive rate (different questions on the same product)
     - Mean latency (ms) and speedup multiplier
     - O(1) `corpus_version` invalidation verification

Usage:
    # Retrieval + Redis Semantic Cache benchmark (uses local Ollama + Postgres + Redis, $0 LLM cost)
    uv run python -m evals.eval_retrieval

    # Include live Gemini generation inside Cache Miss vs. Cache Hit timing
    uv run python -m evals.eval_retrieval --with-llm

    # Tune semantic cache threshold and export raw JSON results
    uv run python -m evals.eval_retrieval --threshold 0.90 --output evals/latest_report.json
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import statistics
import time
import unicodedata
import uuid
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from app.core.config import Settings, get_settings
from app.core.database import create_engine, create_session_factory
from app.core.providers import create_embeddings, create_llm
from app.core.redis import bump_corpus_version, create_redis_client
from app.models.schemas import AskResponse, SearchMode
from app.services.cache import SemanticCache
from app.services.ingestion import delete_document_and_file, ingest_upload
from app.services.rag_chain import generate_answer
from app.services.retrieval import RetrievedChunk, embed_query_text, retrieve_chunks

DEFAULT_DATASET_PATH = Path(__file__).resolve().parent / "dataset.json"
PROJECT_ROOT = Path(__file__).resolve().parent.parent


class RetrievalEvalCase(BaseModel):
    """One labeled question + expected factual evidence for retrieval evaluation."""

    id: str
    category: str
    question: str
    expected_answer: str
    expected_source: str
    required_substrings: list[str] = Field(min_length=1)


class CacheEvalPair(BaseModel):
    """A cold query, a semantically equivalent paraphrase (HIT), and a negative control (MISS)."""

    id: str
    original_question: str
    paraphrase_question: str
    negative_question: str


class AgenticEvalCase(BaseModel):
    """Labeled case for comparing Linear RAG vs. Agentic RAG (answerable + out-of-scope traps)."""

    id: str
    category: str
    question: str
    answerable: bool
    expected_answer: str
    expected_source: str | None = None
    required_substrings: list[str] = Field(default_factory=list)


class EvalDataset(BaseModel):
    """Top-level schema for `evals/dataset.json`."""

    name: str
    description: str
    corpus_files: list[str] = Field(min_length=1)
    retrieval_cases: list[RetrievalEvalCase] = Field(min_length=1)
    cache_pairs: list[CacheEvalPair] = Field(default_factory=list)
    agentic_cases: list[AgenticEvalCase] = Field(default_factory=list)


@dataclass(frozen=True, slots=True)
class RetrievalCaseResult:
    """Per-question evaluation outcome for one retrieval mode."""

    case_id: str
    category: str
    mode: SearchMode
    hit_at_1: float
    hit_at_3: float
    hit_at_k: float
    reciprocal_rank: float
    first_relevant_rank: int | None
    latency_ms: float


@dataclass(frozen=True, slots=True)
class RetrievalModeSummary:
    """Aggregated retrieval metrics for a single `SearchMode`."""

    mode: SearchMode
    total_cases: int
    top_k: int
    recall_at_1: float
    recall_at_3: float
    recall_at_k: float
    mrr_at_k: float
    mean_latency_ms: float
    p95_latency_ms: float
    by_category_recall_at_k: dict[str, float]


@dataclass(frozen=True, slots=True)
class CachePairResult:
    """Measured latencies and cache decisions for one `(original, paraphrase, negative)` triple."""

    pair_id: str
    miss_latency_ms: float
    hit_latency_ms: float
    paraphrase_hit: bool
    paraphrase_similarity: float | None
    negative_false_positive: bool
    negative_similarity: float | None


@dataclass(frozen=True, slots=True)
class CacheBenchmarkSummary:
    """Aggregated Semantic Cache Miss vs. Hit benchmark metrics."""

    total_pairs: int
    threshold: float
    with_llm: bool
    hit_rate: float
    false_positive_rate: float
    mean_miss_latency_ms: float
    mean_hit_latency_ms: float
    speedup_factor: float
    mean_hit_similarity: float | None
    invalidated_after_corpus_bump: bool


def normalize_for_match(text: str) -> str:
    """Lowercase and strip combining diacritics so accent-folded matching works cleanly."""
    decomposed = unicodedata.normalize("NFKD", text)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return " ".join(stripped.lower().split())


def load_eval_dataset(path: Path = DEFAULT_DATASET_PATH) -> EvalDataset:
    """Load and validate an evaluation dataset JSON file."""
    return EvalDataset.model_validate_json(path.read_text(encoding="utf-8"))


def chunk_matches_case(chunk: RetrievedChunk, case: RetrievalEvalCase) -> bool:
    """Return True iff `chunk` comes from `expected_source` and contains all required evidence substrings."""
    if Path(chunk.filename).name != Path(case.expected_source).name:
        return False
    normalized_content = normalize_for_match(chunk.content)
    return all(normalize_for_match(sub) in normalized_content for sub in case.required_substrings)


def first_relevant_rank(
    chunks: Sequence[RetrievedChunk],
    case: RetrievalEvalCase,
    k: int,
) -> int | None:
    """Return the 1-based rank of the first matching chunk within `chunks[:k]`, or `None`."""
    for rank, chunk in enumerate(chunks[:k], start=1):
        if chunk_matches_case(chunk, case):
            return rank
    return None


def compute_recall_at_k(chunks: Sequence[RetrievedChunk], case: RetrievalEvalCase, k: int) -> float:
    """Return 1.0 if a relevant chunk appears in the top-k results, else 0.0."""
    return 1.0 if first_relevant_rank(chunks, case, k) is not None else 0.0


def compute_reciprocal_rank(chunks: Sequence[RetrievedChunk], case: RetrievalEvalCase, k: int) -> float:
    """Return `1 / rank` of the first relevant chunk in `chunks[:k]`, or 0.0 if absent."""
    rank = first_relevant_rank(chunks, case, k)
    return (1.0 / rank) if rank is not None else 0.0


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


def aggregate_retrieval_metrics(
    results: Sequence[RetrievalCaseResult],
    *,
    mode: SearchMode,
    top_k: int,
) -> RetrievalModeSummary:
    """Aggregate per-question retrieval scores and latency statistics for one search mode."""
    total = len(results)
    if total == 0:
        return RetrievalModeSummary(
            mode=mode,
            total_cases=0,
            top_k=top_k,
            recall_at_1=0.0,
            recall_at_3=0.0,
            recall_at_k=0.0,
            mrr_at_k=0.0,
            mean_latency_ms=0.0,
            p95_latency_ms=0.0,
            by_category_recall_at_k={},
        )

    latencies = [r.latency_ms for r in results]
    grouped: dict[str, list[float]] = defaultdict(list)
    for r in results:
        grouped[r.category].append(r.hit_at_k)

    return RetrievalModeSummary(
        mode=mode,
        total_cases=total,
        top_k=top_k,
        recall_at_1=round(sum(r.hit_at_1 for r in results) / total, 4),
        recall_at_3=round(sum(r.hit_at_3 for r in results) / total, 4),
        recall_at_k=round(sum(r.hit_at_k for r in results) / total, 4),
        mrr_at_k=round(sum(r.reciprocal_rank for r in results) / total, 4),
        mean_latency_ms=round(statistics.mean(latencies), 2),
        p95_latency_ms=round(_percentile(latencies, 95.0), 2),
        by_category_recall_at_k={
            cat: round(sum(hits) / len(hits), 4) for cat, hits in sorted(grouped.items())
        },
    )


def aggregate_cache_metrics(
    pair_results: Sequence[CachePairResult],
    *,
    threshold: float,
    with_llm: bool,
    invalidated_after_corpus_bump: bool,
) -> CacheBenchmarkSummary:
    """Aggregate Semantic Cache hit rate, false-positive rate, and Cache Miss vs. Hit latency."""
    total = len(pair_results)
    if total == 0:
        return CacheBenchmarkSummary(
            total_pairs=0,
            threshold=threshold,
            with_llm=with_llm,
            hit_rate=0.0,
            false_positive_rate=0.0,
            mean_miss_latency_ms=0.0,
            mean_hit_latency_ms=0.0,
            speedup_factor=1.0,
            mean_hit_similarity=None,
            invalidated_after_corpus_bump=invalidated_after_corpus_bump,
        )

    hit_sims = [
        r.paraphrase_similarity
        for r in pair_results
        if r.paraphrase_hit and r.paraphrase_similarity is not None
    ]
    mean_miss = statistics.mean(r.miss_latency_ms for r in pair_results)
    mean_hit = statistics.mean(r.hit_latency_ms for r in pair_results)
    speedup = (mean_miss / mean_hit) if mean_hit > 0 else 0.0

    return CacheBenchmarkSummary(
        total_pairs=total,
        threshold=threshold,
        with_llm=with_llm,
        hit_rate=round(sum(1 for r in pair_results if r.paraphrase_hit) / total, 4),
        false_positive_rate=round(sum(1 for r in pair_results if r.negative_false_positive) / total, 4),
        mean_miss_latency_ms=round(mean_miss, 2),
        mean_hit_latency_ms=round(mean_hit, 2),
        speedup_factor=round(speedup, 2),
        mean_hit_similarity=round(statistics.mean(hit_sims), 4) if hit_sims else None,
        invalidated_after_corpus_bump=invalidated_after_corpus_bump,
    )


def format_markdown_report(
    retrieval_summaries: Sequence[RetrievalModeSummary],
    cache_summary: CacheBenchmarkSummary | None,
    *,
    dataset_name: str,
    embedding_model: str,
    llm_model: str,
    top_k: int,
) -> str:
    """Render README-ready GitHub Flavored Markdown comparison tables."""
    lines: list[str] = [
        f"## RAG Evaluation Benchmark (`{dataset_name}`)",
        "",
        f"- **Embedding model:** `{embedding_model}`",
        f"- **LLM model:** `{llm_model}`",
        f"- **Top-K:** `{top_k}`",
        "",
        f"### 1. Retrieval Quality: Vector-only vs. FTS-only vs. Hybrid RRF (Recall@{top_k})",
        "",
        (
            f"| Search Mode | Recall@1 | Recall@3 | Recall@{top_k} "
            f"| MRR@{top_k} | Mean Latency (ms) | P95 Latency (ms) |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    mode_labels: dict[SearchMode, str] = {
        "vector": "Vector-only (`pgvector`)",
        "fts": "FTS-only (`tsvector`)",
        "hybrid": "**Hybrid RRF (`pgvector` + `tsvector`)**",
    }
    for s in retrieval_summaries:
        lines.append(
            f"| {mode_labels.get(s.mode, s.mode)} | {s.recall_at_1 * 100:.1f}% | "
            f"{s.recall_at_3 * 100:.1f}% | {s.recall_at_k * 100:.1f}% | {s.mrr_at_k:.3f} | "
            f"{s.mean_latency_ms:.1f} | {s.p95_latency_ms:.1f} |"
        )

    categories = sorted(
        {cat for s in retrieval_summaries for cat in s.by_category_recall_at_k}
    )
    if categories:
        lines.extend(
            [
                "",
                f"#### Recall@{top_k} by Question Category",
                "",
                "| Category | " + " | ".join(s.mode.upper() for s in retrieval_summaries) + " |",
                "|---|" + "|".join("---:" for _ in retrieval_summaries) + "|",
            ]
        )
        for cat in categories:
            row_vals = [f"{s.by_category_recall_at_k.get(cat, 0.0) * 100:.1f}%" for s in retrieval_summaries]
            lines.append(f"| `{cat}` | " + " | ".join(row_vals) + " |")

    if cache_summary is not None:
        pipeline_scope = "Retrieval + Gemini LLM" if cache_summary.with_llm else "Retrieval-only (no LLM)"
        sim_text = (
            f"{cache_summary.mean_hit_similarity:.4f}"
            if cache_summary.mean_hit_similarity is not None
            else "n/a"
        )
        invalidation_text = "PASS" if cache_summary.invalidated_after_corpus_bump else "FAIL"
        llm_note = " + Gemini LLM" if cache_summary.with_llm else ""
        hit_pct = cache_summary.hit_rate * 100
        fp_pct = cache_summary.false_positive_rate * 100
        lines.extend(
            [
                "",
                f"### 2. Semantic Cache Benchmark: Cache Miss vs. Cache Hit ({pipeline_scope})",
                "",
                "| Path | Mean Latency (ms) | Notes |",
                "|---|---:|---|",
                (
                    f"| **Cache Miss** (Cold query) | {cache_summary.mean_miss_latency_ms:.1f} | "
                    f"Embed + PostgreSQL Hybrid RRF{llm_note} + Redis store |"
                ),
                (
                    f"| **Cache Hit** (Paraphrased query) | {cache_summary.mean_hit_latency_ms:.1f} | "
                    f"Embed + Redis cosine lookup (`threshold={cache_summary.threshold:.2f}`, "
                    f"avg sim `{sim_text}`) |"
                ),
                "",
                f"- **Speedup:** `{cache_summary.speedup_factor:.2f}x` faster on semantic cache hit",
                f"- **Paraphrase Hit Rate:** `{hit_pct:.1f}%` ({cache_summary.total_pairs} pairs)",
                f"- **Negative-Control False-Positive Rate:** `{fp_pct:.1f}%`",
                f"- **`corpus_version` Invalidation Check:** `{invalidation_text}`",
            ]
        )

    return "\n".join(lines) + "\n"


async def run_live_evaluation(
    *,
    dataset_path: Path = DEFAULT_DATASET_PATH,
    top_k: int = 5,
    cache_threshold: float | None = None,
    with_llm: bool = False,
    keep_docs: bool = False,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Run the full live evaluation against Docker PostgreSQL, Redis, and Ollama."""
    resolved_settings = settings or get_settings()
    dataset = load_eval_dataset(dataset_path)
    threshold = cache_threshold if cache_threshold is not None else resolved_settings.semantic_cache_threshold

    engine = create_engine(resolved_settings.database_url)
    session_factory = create_session_factory(engine)
    redis = create_redis_client(resolved_settings.redis_url)
    embedder = create_embeddings(resolved_settings)
    llm = create_llm(resolved_settings) if with_llm else None
    cache = SemanticCache(
        redis=redis,
        threshold=threshold,
        ttl_seconds=resolved_settings.semantic_cache_ttl_seconds,
        max_entries_per_scope=resolved_settings.semantic_cache_max_entries_per_scope,
    )

    ingested_doc_ids: list[uuid.UUID] = []
    run_tag = uuid.uuid4().hex[:8]
    try:
        # 1. Ingest isolated evaluation corpus with a unique comment footer so SHA-256 never
        #    collides with documents the user may already have uploaded in their dev DB.
        async with session_factory() as session:
            for rel_path in dataset.corpus_files:
                file_path = (PROJECT_ROOT / rel_path).resolve()
                raw_bytes = file_path.read_bytes()
                tagged_bytes = raw_bytes + f"\n\n<!-- eval_run:{run_tag} -->\n".encode()
                doc, _chunk_count = await ingest_upload(
                    db=session,
                    filename=file_path.name,
                    content=tagged_bytes,
                    embedder=embedder,
                    settings=resolved_settings,
                )
                ingested_doc_ids.append(doc.id)

        await bump_corpus_version(redis)

        # 2. Evaluate Vector-only vs. FTS-only vs. Hybrid RRF
        modes: tuple[SearchMode, ...] = ("vector", "fts", "hybrid")
        retrieval_summaries: list[RetrievalModeSummary] = []
        raw_retrieval_results: dict[str, list[dict[str, Any]]] = {}

        async with session_factory() as session:
            for mode in modes:
                case_results: list[RetrievalCaseResult] = []
                for case in dataset.retrieval_cases:
                    t0 = time.perf_counter()
                    chunks = await retrieve_chunks(
                        db=session,
                        embedder=embedder,
                        question=case.question,
                        top_k=top_k,
                        document_ids=ingested_doc_ids,
                        search_mode=mode,
                        rrf_k=resolved_settings.rrf_k,
                        embedding_model=resolved_settings.embedding_model,
                        query_prefix=resolved_settings.embedding_query_prefix,
                    )
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    rank = first_relevant_rank(chunks, case, top_k)
                    case_results.append(
                        RetrievalCaseResult(
                            case_id=case.id,
                            category=case.category,
                            mode=mode,
                            hit_at_1=compute_recall_at_k(chunks, case, 1),
                            hit_at_3=compute_recall_at_k(chunks, case, min(3, top_k)),
                            hit_at_k=compute_recall_at_k(chunks, case, top_k),
                            reciprocal_rank=compute_reciprocal_rank(chunks, case, top_k),
                            first_relevant_rank=rank,
                            latency_ms=round(elapsed_ms, 2),
                        )
                    )
                retrieval_summaries.append(
                    aggregate_retrieval_metrics(case_results, mode=mode, top_k=top_k)
                )
                raw_retrieval_results[mode] = [asdict(r) for r in case_results]

        # 3. Evaluate Semantic Cache (Miss vs. Hit + Negative Controls + Invalidation)
        cache_pair_results: list[CachePairResult] = []
        first_query_vector: list[float] | None = None

        async with session_factory() as session:
            for pair in dataset.cache_pairs:
                # Cold pass (Cache Miss)
                t_miss = time.perf_counter()
                corpus_ver = await cache.current_corpus_version()
                q_vec = await embed_query_text(
                    embedder,
                    pair.original_question,
                    embedding_model=resolved_settings.embedding_model,
                    query_prefix=resolved_settings.embedding_query_prefix,
                )
                if first_query_vector is None:
                    first_query_vector = q_vec

                _ = await cache.lookup(
                    query_embedding=q_vec,
                    document_ids=ingested_doc_ids,
                    top_k=top_k,
                    search_mode="hybrid",
                    embedding_model=resolved_settings.embedding_model,
                    llm_model=resolved_settings.llm_model,
                    corpus_version=corpus_ver,
                )
                chunks = await retrieve_chunks(
                    db=session,
                    embedder=embedder,
                    question=pair.original_question,
                    top_k=top_k,
                    document_ids=ingested_doc_ids,
                    search_mode="hybrid",
                    rrf_k=resolved_settings.rrf_k,
                    embedding_model=resolved_settings.embedding_model,
                    query_prefix=resolved_settings.embedding_query_prefix,
                    query_vector=q_vec,
                )
                if llm is not None:
                    answer = await generate_answer(llm=llm, question=pair.original_question, chunks=chunks)
                else:
                    answer = AskResponse(
                        answer=f"Eval cached answer for: {pair.original_question} [1].",
                        grounded=bool(chunks),
                        citations=[],
                    )
                await cache.store(
                    question=pair.original_question,
                    query_embedding=q_vec,
                    response=answer,
                    document_ids=ingested_doc_ids,
                    top_k=top_k,
                    search_mode="hybrid",
                    embedding_model=resolved_settings.embedding_model,
                    llm_model=resolved_settings.llm_model,
                    corpus_version=corpus_ver,
                )
                miss_ms = (time.perf_counter() - t_miss) * 1000.0

                # Warm pass (Paraphrased query -> expected Cache HIT)
                t_hit = time.perf_counter()
                para_vec = await embed_query_text(
                    embedder,
                    pair.paraphrase_question,
                    embedding_model=resolved_settings.embedding_model,
                    query_prefix=resolved_settings.embedding_query_prefix,
                )
                para_hit = await cache.lookup(
                    query_embedding=para_vec,
                    document_ids=ingested_doc_ids,
                    top_k=top_k,
                    search_mode="hybrid",
                    embedding_model=resolved_settings.embedding_model,
                    llm_model=resolved_settings.llm_model,
                )
                hit_ms = (time.perf_counter() - t_hit) * 1000.0

                # Negative control (unrelated question on same product -> expected Cache MISS)
                neg_vec = await embed_query_text(
                    embedder,
                    pair.negative_question,
                    embedding_model=resolved_settings.embedding_model,
                    query_prefix=resolved_settings.embedding_query_prefix,
                )
                neg_hit = await cache.lookup(
                    query_embedding=neg_vec,
                    document_ids=ingested_doc_ids,
                    top_k=top_k,
                    search_mode="hybrid",
                    embedding_model=resolved_settings.embedding_model,
                    llm_model=resolved_settings.llm_model,
                )

                cache_pair_results.append(
                    CachePairResult(
                        pair_id=pair.id,
                        miss_latency_ms=round(miss_ms, 2),
                        hit_latency_ms=round(hit_ms, 2),
                        paraphrase_hit=para_hit is not None,
                        paraphrase_similarity=para_hit.similarity if para_hit is not None else None,
                        negative_false_positive=neg_hit is not None,
                        negative_similarity=neg_hit.similarity if neg_hit is not None else None,
                    )
                )

        # 4. Verify O(1) corpus_version invalidation
        invalidated = True
        if first_query_vector is not None:
            await bump_corpus_version(redis)
            post_bump_hit = await cache.lookup(
                query_embedding=first_query_vector,
                document_ids=ingested_doc_ids,
                top_k=top_k,
                search_mode="hybrid",
                embedding_model=resolved_settings.embedding_model,
                llm_model=resolved_settings.llm_model,
            )
            invalidated = post_bump_hit is None

        cache_summary = aggregate_cache_metrics(
            cache_pair_results,
            threshold=threshold,
            with_llm=with_llm,
            invalidated_after_corpus_bump=invalidated,
        )

        markdown = format_markdown_report(
            retrieval_summaries,
            cache_summary,
            dataset_name=dataset.name,
            embedding_model=resolved_settings.embedding_model,
            llm_model=resolved_settings.llm_model,
            top_k=top_k,
        )
        return {
            "dataset": dataset.name,
            "top_k": top_k,
            "embedding_model": resolved_settings.embedding_model,
            "llm_model": resolved_settings.llm_model,
            "retrieval_summaries": [asdict(s) for s in retrieval_summaries],
            "retrieval_details": raw_retrieval_results,
            "cache_summary": asdict(cache_summary),
            "cache_details": [asdict(r) for r in cache_pair_results],
            "markdown": markdown,
        }
    finally:
        if not keep_docs and ingested_doc_ids:
            async with session_factory() as session:
                for doc_id in ingested_doc_ids:
                    with contextlib.suppress(Exception):
                        await delete_document_and_file(session, doc_id)
            with contextlib.suppress(Exception):
                await bump_corpus_version(redis)
        await redis.aclose()
        await engine.dispose()


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate RAG retrieval quality (Vector vs. Hybrid RRF) and Redis Semantic Cache."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Path to the evaluation dataset JSON file.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Cutoff K for Recall@K and MRR@K (default: 5).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Override SEMANTIC_CACHE_THRESHOLD for cache benchmarking.",
    )
    parser.add_argument(
        "--with-llm",
        action="store_true",
        help="Call the configured LLM (Gemini) on cache misses to measure full end-to-end speedup.",
    )
    parser.add_argument(
        "--keep-docs",
        action="store_true",
        help="Keep ingested evaluation documents in PostgreSQL after the run (deleted by default).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write the full JSON benchmark report.",
    )
    return parser


def main() -> None:
    args = _build_arg_parser().parse_args()
    report = asyncio.run(
        run_live_evaluation(
            dataset_path=args.dataset,
            top_k=args.top_k,
            cache_threshold=args.threshold,
            with_llm=args.with_llm,
            keep_docs=args.keep_docs,
        )
    )
    print(report["markdown"])
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved JSON report to {args.output}")


if __name__ == "__main__":
    main()
