"""LangChain LCEL generation pipeline: Structured Output, SSE streaming, and guardrails.

Generation modes:
  1. Standard (`generate_answer` -> `POST /ask`):
     Uses `llm.with_structured_output(GroundedAnswer)` so the LLM explicitly declares
     `{found, answer, cited_passages}`, then applies deterministic backend guardrails via
     `resolve_grounded_response(...)`.
  2. Streaming (`stream_answer_tokens` + `resolve_streamed_response` -> `POST /ask/stream`):
     Streams plain-text prose tokens directly via `chain.astream(...)` for low
     Time-To-First-Token (TTFT), then parses inline `[n]` markers once streaming finishes
     and enforces the exact same anti-hallucination citation guardrails before emitting the
     final `done` SSE event and populating the semantic cache.
"""

from __future__ import annotations

import re
from collections.abc import AsyncIterator, Sequence
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from pydantic import BaseModel, Field

from app.models.schemas import AskResponse, Citation
from app.services.retrieval import RetrievedChunk

FALLBACK_ANSWER = "I could not find this in the provided documents."
_CITATION_PATTERN = re.compile(r"\[(\d+)\]")


class GroundedAnswer(BaseModel):
    """Structured schema enforced on the LLM via `llm.with_structured_output(...)`."""

    found: bool = Field(
        description=(
            "Set to true ONLY if the numbered context passages contain enough factual "
            "information to directly answer the user's question; otherwise false."
        )
    )
    answer: str = Field(
        description=(
            "Answer written strictly from the provided passages, citing passage numbers inline "
            "like [1] or [2][3]. If `found` is false, reply with the exact fallback message."
        )
    )
    cited_passages: list[int] = Field(
        default_factory=list,
        description=(
            "1-based passage numbers from Context that directly support your answer. "
            "Must be an empty list when `found` is false."
        ),
    )


SYSTEM_PROMPT = f"""You are a precise, strictly grounded knowledge-base assistant.
Answer the user's question using ONLY the numbered context passages below.

Rules:
- Set `found = true` ONLY when the passages directly contain the answer.
- Cite every factual claim inline with its passage number, like [1] or [2][3], and include
  those exact passage numbers in `cited_passages`.
- If the context does not contain enough information to answer, set `found = false`, set
  `cited_passages = []`, and set `answer` to: "{FALLBACK_ANSWER}"
- Never use outside knowledge or invent details not present in the context.

Context:
{{context}}"""

PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        ("human", "{question}"),
    ]
)

STREAM_SYSTEM_PROMPT = f"""You are a precise, strictly grounded knowledge-base assistant.
Answer the user's question in plain text using ONLY the numbered context passages below.

Rules:
- Cite every factual claim inline with its 1-based passage number, like [1] or [2][3].
- If the context does not contain enough information to answer, reply with ONLY this exact sentence:
  {FALLBACK_ANSWER}
- Never use outside knowledge or invent details not present in the context.
- Do not wrap your reply in JSON or markdown code fences.

Context:
{{context}}"""

STREAM_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", STREAM_SYSTEM_PROMPT),
        ("human", "{question}"),
    ]
)


def cite_label(chunk: RetrievedChunk) -> str:
    """Format a human-readable source label (includes page number for PDFs)."""
    return f"{chunk.filename}, p.{chunk.page}" if chunk.page is not None else chunk.filename


def format_context(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks as numbered blocks `[1]`, `[2]`, ... for the LLM prompt."""
    blocks = [
        f"[{index}] ({cite_label(chunk)})\n{chunk.content}" for index, chunk in enumerate(chunks, start=1)
    ]
    return "\n\n".join(blocks)


def make_excerpt(content: str, max_chars: int = 200) -> str:
    """Produce a compact single-line excerpt for API citation payloads."""
    normalized = " ".join(content.split())
    if len(normalized) <= max_chars:
        return normalized
    return normalized[: max_chars - 3].rstrip() + "..."


def build_citations(valid_indices: Sequence[int], chunks: list[RetrievedChunk]) -> list[Citation]:
    """Construct verified `Citation` objects for a validated sequence of 1-based passage indices."""
    return [
        Citation(
            index=idx,
            document_id=chunks[idx - 1].document_id,
            filename=chunks[idx - 1].filename,
            page=chunks[idx - 1].page,
            chunk_index=chunks[idx - 1].chunk_index,
            score=chunks[idx - 1].score,
            vector_score=chunks[idx - 1].vector_score,
            fts_score=chunks[idx - 1].fts_score,
            excerpt=make_excerpt(chunks[idx - 1].content),
        )
        for idx in valid_indices
    ]


def build_rag_chain(llm: BaseChatModel) -> Runnable:
    """Build the Structured-Output LCEL chain: ChatPromptTemplate -> Structured-Output LLM."""
    return PROMPT | llm.with_structured_output(GroundedAnswer)


def build_streaming_rag_chain(llm: BaseChatModel) -> Runnable:
    """Build the streaming LCEL chain: ChatPromptTemplate -> Chat LLM (token chunks)."""
    return STREAM_PROMPT | llm


def extract_chunk_text(chunk: Any) -> str:
    """Extract plain text from a LangChain streamed chunk (handles str and multimodal block lists)."""
    if isinstance(chunk, str):
        return chunk

    content = getattr(chunk, "content", None)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "".join(parts)
    return ""


def extract_inline_citation_indices(text: str, max_index: int) -> list[int]:
    """Extract deduplicated, in-range 1-based `[n]` passage indices in order of first appearance."""
    valid_indices: list[int] = []
    seen: set[int] = set()
    for match in _CITATION_PATTERN.finditer(text):
        idx = int(match.group(1))
        if 1 <= idx <= max_index and idx not in seen:
            seen.add(idx)
            valid_indices.append(idx)
    return valid_indices


def resolve_grounded_response(
    structured: GroundedAnswer,
    chunks: list[RetrievedChunk],
) -> AskResponse:
    """Apply deterministic anti-hallucination guardrails to the LLM's structured output."""
    cleaned_answer = structured.answer.strip()
    if not structured.found or not cleaned_answer:
        return AskResponse(answer=FALLBACK_ANSWER, grounded=False, citations=[])

    # Keep only valid, deduplicated 1-based passage indices in original citation order.
    valid_indices: list[int] = []
    seen: set[int] = set()
    for idx in structured.cited_passages:
        if 1 <= idx <= len(chunks) and idx not in seen:
            seen.add(idx)
            valid_indices.append(idx)

    # Guardrail: an answer claiming `found=True` with zero valid citations is treated as
    # ungrounded rather than risking a hallucination backed by no retrieved evidence.
    if not valid_indices:
        return AskResponse(answer=FALLBACK_ANSWER, grounded=False, citations=[])

    return AskResponse(
        answer=cleaned_answer,
        grounded=True,
        citations=build_citations(valid_indices, chunks),
    )


def resolve_streamed_response(
    answer_text: str,
    chunks: list[RetrievedChunk],
) -> AskResponse:
    """Validate streamed prose and derive verified citations from inline `[n]` markers."""
    cleaned = answer_text.strip()
    if not cleaned or cleaned.lower().startswith(FALLBACK_ANSWER.lower()):
        return AskResponse(answer=FALLBACK_ANSWER, grounded=False, citations=[])

    valid_indices = extract_inline_citation_indices(cleaned, max_index=len(chunks))
    if not valid_indices:
        return AskResponse(answer=FALLBACK_ANSWER, grounded=False, citations=[])

    return AskResponse(
        answer=cleaned,
        grounded=True,
        citations=build_citations(valid_indices, chunks),
    )


async def generate_answer(
    llm: BaseChatModel,
    question: str,
    chunks: list[RetrievedChunk],
) -> AskResponse:
    """Generate a structured, grounded answer and validate its cited passages."""
    if not chunks:
        # Avoid paying LLM latency/tokens when retrieval returns zero passages.
        return AskResponse(answer=FALLBACK_ANSWER, grounded=False, citations=[])

    chain = build_rag_chain(llm)
    raw_output = await chain.ainvoke(
        {
            "context": format_context(chunks),
            "question": question,
        }
    )
    structured = (
        raw_output if isinstance(raw_output, GroundedAnswer) else GroundedAnswer.model_validate(raw_output)
    )
    return resolve_grounded_response(structured, chunks)


async def stream_answer_tokens(
    llm: BaseChatModel,
    question: str,
    chunks: list[RetrievedChunk],
) -> AsyncIterator[str]:
    """Stream non-empty text deltas from the LLM given retrieved context chunks."""
    if not chunks:
        return

    chain = build_streaming_rag_chain(llm)
    async for chunk in chain.astream(
        {
            "context": format_context(chunks),
            "question": question,
        }
    ):
        delta = extract_chunk_text(chunk)
        if delta:
            yield delta
