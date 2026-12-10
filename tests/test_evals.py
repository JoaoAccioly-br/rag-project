"""Unit tests for the Phase 4 evaluation suite (`evals/eval_retrieval.py` & `evals/dataset.json`)."""

from __future__ import annotations

import uuid

import pytest

from app.core.config import Settings
from app.models.schemas import AskResponse, Citation
from app.services.ingestion import chunk_documents, load_file
from app.services.rag_chain import FALLBACK_ANSWER
from app.services.retrieval import RetrievedChunk
from evals.eval_agent import (
    AgentEvalCaseResult,
    aggregate_pipeline_results,
    evaluate_answer_against_case,
    format_agent_comparison_markdown,
)
from evals.eval_retrieval import (
    DEFAULT_DATASET_PATH,
    PROJECT_ROOT,
    AgenticEvalCase,
    CachePairResult,
    RetrievalCaseResult,
    RetrievalEvalCase,
    aggregate_cache_metrics,
    aggregate_retrieval_metrics,
    chunk_matches_case,
    compute_recall_at_k,
    compute_reciprocal_rank,
    format_markdown_report,
    load_eval_dataset,
)


def _chunk(filename: str, content: str, chunk_index: int = 0) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        filename=filename,
        chunk_index=chunk_index,
        content=content,
        page=None,
        score=0.5,
    )


def test_eval_dataset_loads_and_every_case_matches_default_chunked_corpus() -> None:
    """Regression test: every labeled case in `evals/dataset.json` must be retrievable in a single chunk."""
    dataset = load_eval_dataset(DEFAULT_DATASET_PATH)
    settings = Settings()

    all_chunks: list[RetrievedChunk] = []
    for rel_path in dataset.corpus_files:
        path = (PROJECT_ROOT / rel_path).resolve()
        assert path.is_file(), f"Missing corpus file: {rel_path}"
        docs = load_file(path, path.name)
        chunks = chunk_documents(docs, settings.chunk_size, settings.chunk_overlap)
        assert len(chunks) >= 3
        for idx, lc_doc in enumerate(chunks):
            all_chunks.append(_chunk(path.name, lc_doc.page_content, chunk_index=idx))

    assert len(all_chunks) >= 15
    for case in dataset.retrieval_cases:
        matched = [c for c in all_chunks if chunk_matches_case(c, case)]
        assert matched, (
            f"Eval case {case.id} ({case.expected_source}, substrings={case.required_substrings}) "
            "did not match any chunk under default chunk_size/chunk_overlap!"
        )


def test_chunk_matches_case_is_accent_and_case_insensitive_and_checks_source() -> None:
    case = RetrievalEvalCase(
        id="pt-1",
        category="multilingual",
        question="Como fazer descalcificacao?",
        expected_answer="Use DSC-250ML.",
        expected_source="lumetta_service_bulletin.md",
        required_substrings=["descalcificacao", "DSC-250ML"],
    )
    matching = _chunk(
        "lumetta_service_bulletin.md",
        "Descalcificação preventiva: utilize a solução DSC-250ML a cada 160 ciclos.",
    )
    wrong_source = _chunk(
        "aurora_x2_manual.md",
        "Descalcificação preventiva: utilize a solução DSC-250ML.",
    )
    missing_term = _chunk("lumetta_service_bulletin.md", "Descalcificação preventiva sem código.")

    assert chunk_matches_case(matching, case) is True
    assert chunk_matches_case(wrong_source, case) is False
    assert chunk_matches_case(missing_term, case) is False


def test_recall_at_k_and_reciprocal_rank_calculations() -> None:
    case = RetrievalEvalCase(
        id="c1",
        category="exact_code",
        question="What is E04?",
        expected_answer="Transport clip.",
        expected_source="aurora_x2_manual.md",
        required_substrings=["E04", "transport clip"],
    )
    noise = _chunk("aurora_x2_manual.md", "Unrelated milk steaming paragraph.")
    hit = _chunk("aurora_x2_manual.md", "Error E04 means the orange transport clip is installed.")

    ranked = [noise, noise, hit, noise, noise]
    assert compute_recall_at_k(ranked, case, k=1) == 0.0
    assert compute_recall_at_k(ranked, case, k=3) == 1.0
    assert compute_recall_at_k(ranked, case, k=5) == 1.0
    assert compute_reciprocal_rank(ranked, case, k=5) == pytest.approx(1.0 / 3.0)
    assert compute_reciprocal_rank([noise, noise], case, k=5) == 0.0


def test_aggregate_metrics_and_markdown_report_generation() -> None:
    vector_cases = [
        RetrievalCaseResult("r1", "exact_code", "vector", 0.0, 0.0, 0.0, 0.0, None, 20.0),
        RetrievalCaseResult("r2", "semantic_paraphrase", "vector", 1.0, 1.0, 1.0, 1.0, 1, 24.0),
    ]
    hybrid_cases = [
        RetrievalCaseResult("r1", "exact_code", "hybrid", 1.0, 1.0, 1.0, 1.0, 1, 28.0),
        RetrievalCaseResult("r2", "semantic_paraphrase", "hybrid", 1.0, 1.0, 1.0, 1.0, 1, 32.0),
    ]
    vec_summary = aggregate_retrieval_metrics(vector_cases, mode="vector", top_k=5)
    hyb_summary = aggregate_retrieval_metrics(hybrid_cases, mode="hybrid", top_k=5)

    assert vec_summary.recall_at_k == pytest.approx(0.5)
    assert hyb_summary.recall_at_k == pytest.approx(1.0)
    assert hyb_summary.by_category_recall_at_k == {"exact_code": 1.0, "semantic_paraphrase": 1.0}

    cache_pairs = [
        CachePairResult("p1", 1200.0, 30.0, True, 0.9612, False, None),
        CachePairResult("p2", 1400.0, 35.0, True, 0.9488, False, None),
    ]
    cache_summary = aggregate_cache_metrics(
        cache_pairs,
        threshold=0.92,
        with_llm=True,
        invalidated_after_corpus_bump=True,
    )
    assert cache_summary.hit_rate == 1.0
    assert cache_summary.false_positive_rate == 0.0
    assert cache_summary.speedup_factor == pytest.approx(1300.0 / 32.5, abs=0.05)

    md = format_markdown_report(
        [vec_summary, hyb_summary],
        cache_summary,
        dataset_name="test_ds",
        embedding_model="embeddinggemma-2:270m",
        llm_model="gemini-2.5-flash",
        top_k=5,
    )
    assert "Vector-only (`pgvector`)" in md
    assert "**Hybrid RRF (`pgvector` + `tsvector`)**" in md
    assert "Cache Miss" in md
    assert "Cache Hit" in md
    assert "`corpus_version` Invalidation Check:** `PASS`" in md


def test_agentic_eval_scoring_aggregation_and_markdown_report() -> None:
    dataset = load_eval_dataset(DEFAULT_DATASET_PATH)
    assert len(dataset.agentic_cases) >= 6
    assert any(c.answerable for c in dataset.agentic_cases)
    assert any(not c.answerable for c in dataset.agentic_cases)

    ans_case = AgenticEvalCase(
        id="a1",
        category="ambiguous_troubleshooting",
        question="Why did it lock?",
        answerable=True,
        expected_answer="50 additional cycles descaling lockout.",
        expected_source="aurora_x2_manual.md",
        required_substrings=["50", "descal"],
    )
    oos_case = AgenticEvalCase(
        id="a2",
        category="out_of_scope",
        question="HomeKit?",
        answerable=False,
        expected_answer=FALLBACK_ANSWER,
    )

    good_answer = AskResponse(
        answer="Ignoring descaling for 50 additional cycles locks brewing [1].",
        grounded=True,
        citations=[
            Citation(
                index=1,
                document_id=uuid.uuid4(),
                filename="aurora_x2_manual.md",
                page=None,
                chunk_index=0,
                score=0.03,
                excerpt="Ignoring the descaling request for more than 50 additional cycles locks brewing.",
            )
        ],
    )
    abstention = AskResponse(answer=FALLBACK_ANSWER, grounded=False, citations=[])

    assert evaluate_answer_against_case(good_answer, ans_case) is True
    assert evaluate_answer_against_case(abstention, ans_case) is False
    assert evaluate_answer_against_case(abstention, oos_case) is True
    assert evaluate_answer_against_case(good_answer, oos_case) is False

    linear_rows = [
        AgentEvalCaseResult("a1", "ambiguous", "Linear", True, False, False, 1, 0, True, 420.0, []),
        AgentEvalCaseResult("a2", "out_of_scope", "Linear", False, False, True, 1, 0, True, 380.0, []),
    ]
    agent_rows = [
        AgentEvalCaseResult(
            "a1",
            "ambiguous",
            "Agentic",
            True,
            True,
            True,
            2,
            1,
            False,
            950.0,
            [
                "hybrid_retriever",
                "relevance_grader",
                "query_rewriter",
                "hybrid_retriever",
                "grounded_generator",
            ],
        ),
        AgentEvalCaseResult(
            "a2",
            "out_of_scope",
            "Agentic",
            False,
            False,
            True,
            3,
            2,
            True,
            1100.0,
            ["hybrid_retriever", "relevance_grader", "abstain"],
        ),
    ]
    s_linear = aggregate_pipeline_results(linear_rows, pipeline="Linear RAG (Hybrid)")
    s_agent = aggregate_pipeline_results(agent_rows, pipeline="**Agentic RAG (LangGraph)**")
    assert s_linear.answerable_accuracy == 0.0
    assert s_agent.answerable_accuracy == 1.0
    assert s_agent.abstention_accuracy == 1.0
    assert s_agent.mean_rewrites == 1.5

    md = format_agent_comparison_markdown(
        [s_linear, s_agent],
        agent_rows,
        dataset_name=dataset.name,
        embedding_model="embeddinggemma-2:270m",
        llm_model="gemini-2.5-flash",
        max_retries=2,
    )
    assert "Linear RAG vs. Agentic RAG (LangGraph)" in md
    assert "Agentic RAG Execution Trace Summary" in md
    assert "query_rewriter" in md
