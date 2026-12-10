"""Quantitative comparison: Linear RAG (`POST /ask`) vs. Agentic RAG (`LangGraph`) (Phase 5).

Evaluates both pipelines on ambiguous/indirect questions and out-of-scope abstention traps
from `evals/dataset.json` (`agentic_cases`), reporting:
  - Answerable grounded accuracy (grounded=True + expected factual keywords & source cited)
  - Unanswerable abstention accuracy (grounded=False without hallucinating)
  - Overall accuracy
  - Mean & P95 latency (ms)
  - Agentic execution telemetry (mean retrieval attempts, mean query rewrites, visited nodes)

Usage:
    uv run python -m evals.eval_agent
    uv run python -m evals.eval_agent --max-retries 2 --output evals/agent_report.json
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import statistics
import time
import uuid
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from app.core.config import Settings, get_settings
from app.core.database import create_engine, create_session_factory
from app.core.providers import create_embeddings, create_llm
from app.core.redis import bump_corpus_version, create_redis_client
from app.models.schemas import AskResponse
from app.services.agent_graph import run_agent_rag
from app.services.ingestion import delete_document_and_file, ingest_upload
from app.services.rag_chain import generate_answer
from app.services.retrieval import retrieve_chunks
from evals.eval_retrieval import (
    DEFAULT_DATASET_PATH,
    PROJECT_ROOT,
    AgenticEvalCase,
    load_eval_dataset,
    normalize_for_match,
)


@dataclass(frozen=True, slots=True)
class AgentEvalCaseResult:
    """Single-question comparison result for either Linear RAG or Agentic RAG."""

    case_id: str
    category: str
    pipeline: str
    answerable: bool
    grounded: bool
    passed: bool
    attempts: int
    rewrites: int
    abstained: bool
    latency_ms: float
    visited_nodes: list[str]


@dataclass(frozen=True, slots=True)
class PipelineComparisonSummary:
    """Aggregated quality, abstention, retry, and latency metrics for one pipeline."""

    pipeline: str
    total_cases: int
    answerable_accuracy: float
    abstention_accuracy: float
    overall_accuracy: float
    mean_attempts: float
    mean_rewrites: float
    mean_latency_ms: float
    p95_latency_ms: float


def evaluate_answer_against_case(response: AskResponse, case: AgenticEvalCase) -> bool:
    """Judge whether `response` satisfied an answerable or out-of-scope eval case."""
    if not case.answerable:
        return (not response.grounded) and (len(response.citations) == 0)

    if not response.grounded or not response.citations:
        return False

    if case.expected_source is not None:
        cited_files = {Path(c.filename).name for c in response.citations}
        if Path(case.expected_source).name not in cited_files:
            return False

    combined_text = normalize_for_match(
        " ".join([response.answer, *(c.excerpt for c in response.citations)])
    )
    return all(normalize_for_match(sub) in combined_text for sub in case.required_substrings)


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


def aggregate_pipeline_results(
    results: Sequence[AgentEvalCaseResult],
    *,
    pipeline: str,
) -> PipelineComparisonSummary:
    """Aggregate accuracy, abstention, retry, and latency metrics for a pipeline."""
    total = len(results)
    if total == 0:
        return PipelineComparisonSummary(
            pipeline=pipeline,
            total_cases=0,
            answerable_accuracy=0.0,
            abstention_accuracy=0.0,
            overall_accuracy=0.0,
            mean_attempts=0.0,
            mean_rewrites=0.0,
            mean_latency_ms=0.0,
            p95_latency_ms=0.0,
        )

    answerable_rows = [r for r in results if r.answerable]
    unanswerable_rows = [r for r in results if not r.answerable]
    latencies = [r.latency_ms for r in results]

    ans_acc = (
        sum(1 for r in answerable_rows if r.passed) / len(answerable_rows)
        if answerable_rows
        else 1.0
    )
    abs_acc = (
        sum(1 for r in unanswerable_rows if r.passed) / len(unanswerable_rows)
        if unanswerable_rows
        else 1.0
    )
    overall_acc = sum(1 for r in results if r.passed) / total

    return PipelineComparisonSummary(
        pipeline=pipeline,
        total_cases=total,
        answerable_accuracy=round(ans_acc, 4),
        abstention_accuracy=round(abs_acc, 4),
        overall_accuracy=round(overall_acc, 4),
        mean_attempts=round(statistics.mean(r.attempts for r in results), 2),
        mean_rewrites=round(statistics.mean(r.rewrites for r in results), 2),
        mean_latency_ms=round(statistics.mean(latencies), 1),
        p95_latency_ms=round(_percentile(latencies, 95.0), 1),
    )


def format_agent_comparison_markdown(
    summaries: Sequence[PipelineComparisonSummary],
    agent_details: Sequence[AgentEvalCaseResult],
    *,
    dataset_name: str,
    embedding_model: str,
    llm_model: str,
    max_retries: int,
) -> str:
    """Render README-ready Markdown comparing Linear RAG vs. Agentic RAG (LangGraph)."""
    lines = [
        f"## Linear RAG vs. Agentic RAG (LangGraph) Benchmark (`{dataset_name}`)",
        "",
        f"- **Embedding model:** `{embedding_model}`",
        f"- **LLM model:** `{llm_model}`",
        f"- **Agent max retries:** `{max_retries}`",
        "",
        (
            "| Pipeline | Answerable Acc. | Abstention Acc. | Overall Acc. "
            "| Avg Attempts | Avg Rewrites | Mean Latency (ms) | P95 Latency (ms) |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summaries:
        lines.append(
            f"| {s.pipeline} | {s.answerable_accuracy * 100:.1f}% | "
            f"{s.abstention_accuracy * 100:.1f}% | {s.overall_accuracy * 100:.1f}% | "
            f"{s.mean_attempts:.2f} | {s.mean_rewrites:.2f} | "
            f"{s.mean_latency_ms:.1f} | {s.p95_latency_ms:.1f} |"
        )

    if agent_details:
        lines.extend(
            [
                "",
                "### Agentic RAG Execution Trace Summary",
                "",
                "| Case | Category | Answerable | Passed | Rewrites | Latency (ms) | Visited Nodes |",
                "|---|---|---:|---:|---:|---:|---|",
            ]
        )
        for row in agent_details:
            path = " -> ".join(row.visited_nodes)
            lines.append(
                f"| `{row.case_id}` | `{row.category}` | "
                f"{'Yes' if row.answerable else 'No'} | "
                f"{'PASS' if row.passed else 'FAIL'} | "
                f"{row.rewrites} | {row.latency_ms:.1f} | `{path}` |"
            )

    return "\n".join(lines) + "\n"


async def run_live_agent_evaluation(
    *,
    dataset_path: Path = DEFAULT_DATASET_PATH,
    top_k: int = 5,
    max_retries: int | None = None,
    keep_docs: bool = False,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Run live Linear RAG vs. Agentic RAG benchmark against Docker Postgres, Ollama, and Gemini."""
    resolved_settings = settings or get_settings()
    dataset = load_eval_dataset(dataset_path)
    if not dataset.agentic_cases:
        raise ValueError(f"No `agentic_cases` found in {dataset_path}.")

    effective_max_retries = (
        resolved_settings.agent_max_retries if max_retries is None else max_retries
    )
    engine = create_engine(resolved_settings.database_url)
    session_factory = create_session_factory(engine)
    redis = create_redis_client(resolved_settings.redis_url)
    embedder = create_embeddings(resolved_settings)
    llm = create_llm(resolved_settings)

    ingested_doc_ids: list[uuid.UUID] = []
    run_tag = uuid.uuid4().hex[:8]
    try:
        async with session_factory() as session:
            for rel_path in dataset.corpus_files:
                file_path = (PROJECT_ROOT / rel_path).resolve()
                tagged = file_path.read_bytes() + f"\n\n<!-- agent_eval:{run_tag} -->\n".encode()
                doc, _ = await ingest_upload(
                    db=session,
                    filename=file_path.name,
                    content=tagged,
                    embedder=embedder,
                    settings=resolved_settings,
                )
                ingested_doc_ids.append(doc.id)

        await bump_corpus_version(redis)

        linear_results: list[AgentEvalCaseResult] = []
        agent_results: list[AgentEvalCaseResult] = []

        async with session_factory() as session:
            for case in dataset.agentic_cases:
                # 1. Linear RAG (Phase 2 Hybrid Search -> Structured Output)
                t0 = time.perf_counter()
                chunks = await retrieve_chunks(
                    db=session,
                    embedder=embedder,
                    question=case.question,
                    top_k=top_k,
                    document_ids=ingested_doc_ids,
                    search_mode="hybrid",
                    rrf_k=resolved_settings.rrf_k,
                    embedding_model=resolved_settings.embedding_model,
                    query_prefix=resolved_settings.embedding_query_prefix,
                )
                linear_resp = await generate_answer(llm=llm, question=case.question, chunks=chunks)
                linear_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                linear_results.append(
                    AgentEvalCaseResult(
                        case_id=case.id,
                        category=case.category,
                        pipeline="Linear RAG (Hybrid)",
                        answerable=case.answerable,
                        grounded=linear_resp.grounded,
                        passed=evaluate_answer_against_case(linear_resp, case),
                        attempts=1,
                        rewrites=0,
                        abstained=not linear_resp.grounded,
                        latency_ms=linear_ms,
                        visited_nodes=["hybrid_retriever", "grounded_generator"],
                    )
                )

                # 2. Agentic RAG (Phase 5 LangGraph state machine)
                agent_resp = await run_agent_rag(
                    db=session,
                    embedder=embedder,
                    llm=llm,
                    settings=resolved_settings,
                    question=case.question,
                    top_k=top_k,
                    document_ids=ingested_doc_ids,
                    search_mode="hybrid",
                    max_retries=effective_max_retries,
                )
                trace = agent_resp.agent_trace
                agent_results.append(
                    AgentEvalCaseResult(
                        case_id=case.id,
                        category=case.category,
                        pipeline="**Agentic RAG (LangGraph)**",
                        answerable=case.answerable,
                        grounded=agent_resp.grounded,
                        passed=evaluate_answer_against_case(agent_resp, case),
                        attempts=trace.attempts,
                        rewrites=trace.rewrites_performed,
                        abstained=trace.abstained,
                        latency_ms=trace.total_latency_ms,
                        visited_nodes=list(trace.visited_nodes),
                    )
                )

        summaries = [
            aggregate_pipeline_results(linear_results, pipeline="Linear RAG (Hybrid)"),
            aggregate_pipeline_results(agent_results, pipeline="**Agentic RAG (LangGraph)**"),
        ]
        markdown = format_agent_comparison_markdown(
            summaries,
            agent_results,
            dataset_name=dataset.name,
            embedding_model=resolved_settings.embedding_model,
            llm_model=resolved_settings.llm_model,
            max_retries=effective_max_retries,
        )
        return {
            "dataset": dataset.name,
            "max_retries": effective_max_retries,
            "summaries": [asdict(s) for s in summaries],
            "linear_details": [asdict(r) for r in linear_results],
            "agent_details": [asdict(r) for r in agent_results],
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
        description="Compare Linear RAG vs. Agentic RAG (LangGraph) on ambiguous and out-of-scope cases."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-retries", type=int, default=None)
    parser.add_argument("--keep-docs", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    return parser


def main() -> None:
    args = _build_arg_parser().parse_args()
    report = asyncio.run(
        run_live_agent_evaluation(
            dataset_path=args.dataset,
            top_k=args.top_k,
            max_retries=args.max_retries,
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
