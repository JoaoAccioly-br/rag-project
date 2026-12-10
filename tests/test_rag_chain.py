"""Unit tests for context formatting, Structured Output, and anti-hallucination guardrails."""

from __future__ import annotations

import uuid

from langchain_core.messages import AIMessageChunk

from app.services.rag_chain import (
    FALLBACK_ANSWER,
    GroundedAnswer,
    cite_label,
    extract_chunk_text,
    extract_inline_citation_indices,
    format_context,
    generate_answer,
    make_excerpt,
    resolve_grounded_response,
    resolve_streamed_response,
    stream_answer_tokens,
)
from app.services.retrieval import RetrievedChunk
from tests.conftest import RecordingFakeChatModel


def _sample_chunk(
    *,
    filename: str = "manual.pdf",
    page: int | None = 3,
    chunk_index: int = 2,
    score: float = 0.032,
    vector_score: float | None = 0.87,
    fts_score: float | None = 0.42,
    content: str = "Operating the machine with the transport clip installed causes error E04.",
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        filename=filename,
        chunk_index=chunk_index,
        content=content,
        page=page,
        score=score,
        vector_score=vector_score,
        fts_score=fts_score,
    )


def test_cite_label_handles_pdf_page_and_markdown_without_page() -> None:
    assert cite_label(_sample_chunk(filename="manual.pdf", page=4)) == "manual.pdf, p.4"
    assert cite_label(_sample_chunk(filename="notes.md", page=None)) == "notes.md"


def test_format_context_numbers_passages_starting_at_one() -> None:
    chunks = [
        _sample_chunk(filename="manual.pdf", page=2),
        _sample_chunk(filename="notes.md", page=None),
    ]
    formatted = format_context(chunks)
    assert "[1] (manual.pdf, p.2)" in formatted
    assert "[2] (notes.md)" in formatted


def test_make_excerpt_collapses_whitespace_and_truncates() -> None:
    text = "Line one\n\n   line two   " + ("x" * 250)
    excerpt = make_excerpt(text, max_chars=40)
    assert "\n" not in excerpt
    assert len(excerpt) <= 40
    assert excerpt.endswith("...")


async def test_generate_answer_returns_fallback_without_calling_llm_when_empty() -> None:
    fake_llm = RecordingFakeChatModel(received_messages=[])
    result = await generate_answer(llm=fake_llm, question="Anything?", chunks=[])

    assert result.answer == FALLBACK_ANSWER
    assert result.grounded is False
    assert result.citations == []
    assert fake_llm.received_messages == []


async def test_generate_answer_returns_only_cited_passages_with_retriever_scores() -> None:
    chunk_1 = _sample_chunk(
        filename="noise.md", page=None, chunk_index=0, score=0.016, vector_score=0.71, fts_score=None
    )
    chunk_2 = _sample_chunk(
        filename="aurora.md", page=None, chunk_index=4, score=0.032, vector_score=0.91, fts_score=0.55
    )
    fake_llm = RecordingFakeChatModel(
        structured_reply=GroundedAnswer(
            found=True,
            answer="Error E04 is caused by the orange transport clip [2].",
            cited_passages=[2],
        ),
        received_messages=[],
    )

    result = await generate_answer(
        llm=fake_llm,
        question="What causes error E04?",
        chunks=[chunk_1, chunk_2],
    )

    assert result.grounded is True
    assert result.answer == "Error E04 is caused by the orange transport clip [2]."
    # Only passage [2] was cited, so un-cited noise passage [1] is omitted!
    assert len(result.citations) == 1
    citation = result.citations[0]
    assert citation.index == 2
    assert citation.filename == "aurora.md"
    assert citation.score == 0.032
    assert citation.vector_score == 0.91
    assert citation.fts_score == 0.55
    assert citation.document_id == chunk_2.document_id
    # Confirm prompt contained both numbered passages and the user's question.
    assert len(fake_llm.received_messages) == 1
    rendered_system = str(fake_llm.received_messages[0][0].content)
    rendered_human = str(fake_llm.received_messages[0][1].content)
    assert "[2] (aurora.md)" in rendered_system
    assert rendered_human == "What causes error E04?"


def test_resolve_grounded_response_enforces_fallback_when_found_is_false() -> None:
    chunks = [_sample_chunk()]
    structured = GroundedAnswer(
        found=False,
        answer="Some stray explanation",
        cited_passages=[1],
    )

    result = resolve_grounded_response(structured, chunks)
    assert result.answer == FALLBACK_ANSWER
    assert result.grounded is False
    assert result.citations == []


def test_resolve_grounded_response_strips_hallucinated_and_duplicate_citation_ids() -> None:
    chunks = [_sample_chunk(filename="doc1.md", page=None), _sample_chunk(filename="doc2.md", page=None)]
    structured = GroundedAnswer(
        found=True,
        answer="Answer citing valid and bogus ids [1][99].",
        cited_passages=[1, 99, 0, -2, 1],
    )

    result = resolve_grounded_response(structured, chunks)
    assert result.grounded is True
    assert [c.index for c in result.citations] == [1]


def test_resolve_grounded_response_falls_back_when_found_true_but_zero_valid_citations() -> None:
    """Guardrail regression test: `found=True` with no valid citations must abstain safely."""
    chunks = [_sample_chunk()]
    structured = GroundedAnswer(
        found=True,
        answer="Paris is the capital of France.",
        cited_passages=[99],
    )

    result = resolve_grounded_response(structured, chunks)
    assert result.answer == FALLBACK_ANSWER
    assert result.grounded is False
    assert result.citations == []


def test_extract_inline_citation_indices_preserves_order_deduplicates_and_filters_bounds() -> None:
    text = "First fact [2], second [1], duplicate [2], invalid [0] and [99]."
    assert extract_inline_citation_indices(text, max_index=3) == [2, 1]


def test_extract_chunk_text_supports_str_message_and_multimodal_block_lists() -> None:
    assert extract_chunk_text("plain") == "plain"
    assert extract_chunk_text(AIMessageChunk(content="hello")) == "hello"
    assert (
        extract_chunk_text(
            AIMessageChunk(content=[{"type": "text", "text": "part 1 "}, {"type": "text", "text": "part 2"}])
        )
        == "part 1 part 2"
    )


def test_resolve_streamed_response_builds_citations_and_enforces_uncited_guardrail() -> None:
    chunks = [
        _sample_chunk(filename="noise.md", page=None, chunk_index=0),
        _sample_chunk(filename="aurora.md", page=2, chunk_index=1),
    ]

    grounded = resolve_streamed_response("Error E04 is caused by the transport clip [2][99].", chunks)
    assert grounded.grounded is True
    assert [c.index for c in grounded.citations] == [2]
    assert grounded.citations[0].filename == "aurora.md"
    assert grounded.citations[0].page == 2

    # Uncited streamed prose must fall back to FALLBACK_ANSWER instead of passing as grounded.
    uncited = resolve_streamed_response("Paris is the capital of France.", chunks)
    assert uncited.grounded is False
    assert uncited.answer == FALLBACK_ANSWER
    assert uncited.citations == []

    # Explicit abstention with stray brackets must still remain ungrounded.
    abstained = resolve_streamed_response(FALLBACK_ANSWER, chunks)
    assert abstained.grounded is False
    assert abstained.citations == []


async def test_stream_answer_tokens_yields_incremental_deltas() -> None:
    fake_llm = RecordingFakeChatModel(
        stream_chunks=["Error E04 ", "comes from ", "the transport clip [1]."],
        received_messages=[],
    )
    chunks = [_sample_chunk(filename="aurora.md", page=1)]

    deltas = [
        delta
        async for delta in stream_answer_tokens(
            llm=fake_llm,
            question="What causes E04?",
            chunks=chunks,
        )
    ]

    assert deltas == ["Error E04 ", "comes from ", "the transport clip [1]."]
    assert len(fake_llm.received_messages) == 1
    assert "[1] (aurora.md, p.1)" in str(fake_llm.received_messages[0][0].content)
