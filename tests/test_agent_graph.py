"""Unit & regression tests for the Phase 5 LangGraph Agentic RAG state machine."""

from __future__ import annotations

import asyncio
import uuid
from unittest.mock import AsyncMock, patch

from app.core.config import Settings
from app.services.agent_graph import (
    RelevanceGrade,
    RewrittenQuery,
    route_after_grading,
    run_agent_rag,
    validate_relevant_indices,
)
from app.services.rag_chain import FALLBACK_ANSWER, GroundedAnswer
from app.services.retrieval import RetrievedChunk
from tests.conftest import RecordingFakeChatModel, RecordingFakeEmbeddings, unit_axis_vector


def _chunk(content: str, *, filename: str = "aurora_x2_manual.md", idx: int = 0) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        filename=filename,
        chunk_index=idx,
        content=content,
        page=1,
        score=0.032,
        vector_score=0.91,
        fts_score=0.48,
    )


def test_validate_relevant_indices_deduplicates_and_filters_out_of_range() -> None:
    assert validate_relevant_indices([2, 1, 2, 0, -1, 99], chunk_count=3) == [2, 1]
    assert validate_relevant_indices([99, 0], chunk_count=2) == []


def test_route_after_grading_decisions() -> None:
    sample = [_chunk("Relevant evidence")]
    assert route_after_grading({"is_relevant": True, "relevant_chunks": sample}) == "grounded_generator"
    assert (
        route_after_grading({"is_relevant": False, "relevant_chunks": [], "retries": 0, "max_retries": 2})
        == "query_rewriter"
    )
    assert (
        route_after_grading({"is_relevant": False, "relevant_chunks": [], "retries": 2, "max_retries": 2})
        == "abstain"
    )
    # Guardrail: `is_relevant=True` with empty `relevant_chunks` must never route to generation.
    assert (
        route_after_grading({"is_relevant": True, "relevant_chunks": [], "retries": 2, "max_retries": 2})
        == "abstain"
    )


async def test_agent_graph_answers_on_first_attempt_without_rewriting() -> None:
    noise = _chunk("General intro paragraph.", idx=0)
    evidence = _chunk("Error E04 is caused by the orange transport clip.", idx=1)
    fake_llm = RecordingFakeChatModel(
        structured_replies_by_schema={
            "RelevanceGrade": [
                RelevanceGrade(relevant=True, relevant_indices=[2], reason="Passage 2 explains E04.")
            ],
            "GroundedAnswer": [
                GroundedAnswer(
                    found=True,
                    answer="Remove the orange transport clip under the drip tray [1].",
                    cited_passages=[1],
                )
            ],
        },
        received_messages=[],
    )
    initial_vec = unit_axis_vector(5)
    mock_retrieve = AsyncMock(return_value=[noise, evidence])

    with patch("app.services.agent_graph.retrieve_chunks", new=mock_retrieve):
        result = await run_agent_rag(
            db=AsyncMock(),
            embedder=RecordingFakeEmbeddings(),
            llm=fake_llm,
            settings=Settings(agent_max_retries=2),
            question="What causes error E04?",
            initial_query_vector=initial_vec,
        )

    assert result.grounded is True
    assert "orange transport clip" in result.answer
    # Only the validated passage (`evidence`, chunk_index=1) was passed to grounded_generator.
    assert len(result.citations) == 1
    assert result.citations[0].chunk_index == 1
    assert result.agent_trace.visited_nodes == [
        "hybrid_retriever",
        "relevance_grader",
        "grounded_generator",
    ]
    assert result.agent_trace.attempts == 1
    assert result.agent_trace.rewrites_performed == 0
    assert result.agent_trace.queries_tried == ["What causes error E04?"]
    assert result.agent_trace.abstained is False
    assert result.agent_trace.abstain_reason is None
    assert len(result.agent_trace.step_latencies) == 3
    # Attempt 1 reused the pre-computed query vector.
    assert mock_retrieve.await_args.kwargs["query_vector"] == initial_vec


async def test_agent_graph_self_corrects_via_query_rewrite_and_re_embeds_rewritten_query() -> None:
    weak_chunk = _chunk("Aurora X2 uses a 1.8 L water tank.", idx=0)
    target_chunk = _chunk(
        "Ignoring the descaling request for more than 50 additional cycles locks brewing.",
        idx=4,
    )
    fake_llm = RecordingFakeChatModel(
        structured_replies_by_schema={
            "RelevanceGrade": [
                RelevanceGrade(
                    relevant=False,
                    relevant_indices=[],
                    reason="Retrieved water tank specs instead of brewing lockout cause.",
                ),
                RelevanceGrade(
                    relevant=True,
                    relevant_indices=[1],
                    reason="Passage 1 explains the 50-cycle descaling lockout.",
                ),
            ],
            "RewrittenQuery": [
                RewrittenQuery(
                    rewritten_query="Aurora X2 brewing locked descaling warning cycles",
                    rationale="Map 'maintenance lockout' to descaling terminology.",
                )
            ],
            "GroundedAnswer": [
                GroundedAnswer(
                    found=True,
                    answer="Ignoring descaling for >50 additional cycles locks brewing [1].",
                    cited_passages=[1],
                )
            ],
        },
        received_messages=[],
    )
    mock_retrieve = AsyncMock(side_effect=[[weak_chunk], [target_chunk]])
    initial_vec = unit_axis_vector(2)

    with patch("app.services.agent_graph.retrieve_chunks", new=mock_retrieve):
        result = await run_agent_rag(
            db=AsyncMock(),
            embedder=RecordingFakeEmbeddings(),
            llm=fake_llm,
            settings=Settings(agent_max_retries=2),
            question="Why did my machine lock me out after ignoring a maintenance alert?",
            initial_query_vector=initial_vec,
        )

    assert result.grounded is True
    assert result.agent_trace.abstained is False
    assert result.agent_trace.attempts == 2
    assert result.agent_trace.rewrites_performed == 1
    assert result.agent_trace.visited_nodes == [
        "hybrid_retriever",
        "relevance_grader",
        "query_rewriter",
        "hybrid_retriever",
        "relevance_grader",
        "grounded_generator",
    ]
    assert result.agent_trace.queries_tried == [
        "Why did my machine lock me out after ignoring a maintenance alert?",
        "Aurora X2 brewing locked descaling warning cycles",
    ]
    # Regression invariant: attempt 1 reused initial_vec, attempt 2 passed query_vector=None
    # so the rewritten query is freshly embedded rather than reusing the old query vector!
    assert mock_retrieve.await_args_list[0].kwargs["query_vector"] == initial_vec
    assert mock_retrieve.await_args_list[1].kwargs["query_vector"] is None


async def test_agent_graph_abstains_cleanly_after_max_retries_exhausted() -> None:
    """Regression test: after `max_retries` failed rewrites, graph routes to `abstain` (no generation)."""
    irrelevant = _chunk("Aurora X2 weighs 11.2 kg.", idx=0)
    fake_llm = RecordingFakeChatModel(
        structured_replies_by_schema={
            "RelevanceGrade": [
                RelevanceGrade(relevant=False, relevant_indices=[], reason="No HomeKit info."),
                RelevanceGrade(relevant=False, relevant_indices=[], reason="Still no HomeKit info."),
                RelevanceGrade(relevant=False, relevant_indices=[], reason="Not in corpus."),
            ],
            "RewrittenQuery": [
                RewrittenQuery(rewritten_query="Aurora X2 Apple HomeKit smart home integration"),
                RewrittenQuery(rewritten_query="Lumetta Brew Matter HomeKit pairing"),
            ],
            "GroundedAnswer": [
                GroundedAnswer(found=True, answer="SHOULD NEVER BE CALLED", cited_passages=[1])
            ],
        },
        received_messages=[],
    )
    mock_retrieve = AsyncMock(return_value=[irrelevant])

    with patch("app.services.agent_graph.retrieve_chunks", new=mock_retrieve):
        result = await run_agent_rag(
            db=AsyncMock(),
            embedder=RecordingFakeEmbeddings(),
            llm=fake_llm,
            settings=Settings(agent_max_retries=2),
            question="How do I pair Aurora X2 with Apple HomeKit?",
        )

    assert result.grounded is False
    assert result.answer == FALLBACK_ANSWER
    assert result.citations == []
    assert result.agent_trace.abstained is True
    assert result.agent_trace.abstain_reason == "max_retries_exhausted"
    assert result.agent_trace.attempts == 3
    assert result.agent_trace.rewrites_performed == 2
    assert "grounded_generator" not in result.agent_trace.visited_nodes
    assert result.agent_trace.visited_nodes[-1] == "abstain"


async def test_agent_graph_skips_llm_grader_when_retrieval_returns_zero_chunks() -> None:
    fake_llm = RecordingFakeChatModel(received_messages=[])

    with patch("app.services.agent_graph.retrieve_chunks", new=AsyncMock(return_value=[])):
        result = await run_agent_rag(
            db=AsyncMock(),
            embedder=RecordingFakeEmbeddings(),
            llm=fake_llm,
            settings=Settings(agent_max_retries=0),
            question="Anything in an empty KB?",
        )

    assert result.grounded is False
    assert result.answer == FALLBACK_ANSWER
    assert result.agent_trace.abstained is True
    assert result.agent_trace.abstain_reason == "no_chunks_found"
    assert result.agent_trace.visited_nodes == ["hybrid_retriever", "relevance_grader", "abstain"]
    # Zero LLM calls were made because both grading and abstention short-circuited!
    assert fake_llm.received_messages == []


async def test_agent_graph_rejects_malformed_grade_with_out_of_range_indices() -> None:
    """Regression test: grader claiming relevant=True with invalid indices must NOT pass to generator."""
    chunk = _chunk("Unrelated specs.", idx=0)
    fake_llm = RecordingFakeChatModel(
        structured_replies_by_schema={
            "RelevanceGrade": [
                RelevanceGrade(relevant=True, relevant_indices=[99], reason="Bogus index"),
            ],
        },
        received_messages=[],
    )

    with patch("app.services.agent_graph.retrieve_chunks", new=AsyncMock(return_value=[chunk])):
        result = await run_agent_rag(
            db=AsyncMock(),
            embedder=RecordingFakeEmbeddings(),
            llm=fake_llm,
            settings=Settings(agent_max_retries=0),
            question="Bogus?",
        )

    assert result.grounded is False
    assert result.agent_trace.abstained is True
    assert result.agent_trace.visited_nodes == ["hybrid_retriever", "relevance_grader", "abstain"]


async def test_agent_graph_short_circuits_empty_document_ids_scope() -> None:
    fake_llm = RecordingFakeChatModel(received_messages=[])
    mock_retrieve = AsyncMock()

    with patch("app.services.agent_graph.retrieve_chunks", new=mock_retrieve):
        result = await run_agent_rag(
            db=AsyncMock(),
            embedder=RecordingFakeEmbeddings(),
            llm=fake_llm,
            settings=Settings(),
            question="What causes E04?",
            document_ids=[],
        )

    assert result.grounded is False
    assert result.answer == FALLBACK_ANSWER
    assert result.agent_trace.abstained is True
    assert result.agent_trace.abstain_reason == "empty_document_scope"
    assert result.agent_trace.attempts == 0
    assert mock_retrieve.await_count == 0
    assert fake_llm.received_messages == []


async def test_agent_graph_timeout_guardrail_abstains_cleanly_without_hanging() -> None:
    """Regression test: slow retrieval exceeding `timeout_seconds` abstains safely with telemetry."""

    async def _slow_retrieve(**_kwargs):
        await asyncio.sleep(0.5)
        return [_chunk("Too late")]

    with patch("app.services.agent_graph.retrieve_chunks", new=_slow_retrieve):
        result = await run_agent_rag(
            db=AsyncMock(),
            embedder=RecordingFakeEmbeddings(),
            llm=RecordingFakeChatModel(received_messages=[]),
            settings=Settings(agent_max_retries=2, agent_timeout_seconds=0.05),
            question="Will timeout trigger?",
        )

    assert result.grounded is False
    assert result.answer == FALLBACK_ANSWER
    assert result.citations == []
    assert result.agent_trace.abstained is True
    assert result.agent_trace.abstain_reason == "timeout_exceeded"
    assert result.agent_trace.visited_nodes[-1] == "abstain"
