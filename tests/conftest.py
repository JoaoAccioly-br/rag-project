"""Shared pytest fixtures and deterministic fake AI/Redis providers.

Why fake providers matter in RAG engineering:
  Calling real Ollama + Gemini in CI is slow, flaky, and costs money. Because our services
  depend only on LangChain's `Embeddings` and `BaseChatModel` interfaces (and Redis via DI),
  we can inject deterministic fakes here to test chunking, prefixes, vector/FTS/RRF ranking,
  HTTP validation, Structured Output guardrails, Redis semantic caching, and SSE streaming
  in milliseconds at $0 cost.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterator
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import Runnable, RunnableLambda
from pydantic import BaseModel

from app.models.db import EMBEDDING_DIMENSION


def unit_axis_vector(axis: int, dim: int = EMBEDDING_DIMENSION) -> list[float]:
    """Return a unit vector with 1.0 at `axis` and 0.0 elsewhere (exact cosine math)."""
    vec = [0.0] * dim
    vec[axis % dim] = 1.0
    return vec


def deterministic_vector(text: str, dim: int = EMBEDDING_DIMENSION) -> list[float]:
    """Produce a reproducible normalized vector from text via SHA-256."""
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    raw = [((digest[i % len(digest)] / 255.0) * 2.0 - 1.0) for i in range(dim)]
    norm = math.sqrt(sum(x * x for x in raw)) or 1.0
    return [x / norm for x in raw]


class RecordingFakeEmbeddings(Embeddings):
    """Deterministic `Embeddings` implementation that records every input text and batch."""

    def __init__(
        self,
        dim: int = EMBEDDING_DIMENSION,
        keyword_axes: dict[str, int] | None = None,
    ) -> None:
        self.dim = dim
        self.keyword_axes = keyword_axes or {}
        self.document_batches: list[list[str]] = []
        self.queries: list[str] = []

    def _vector_for(self, text: str) -> list[float]:
        lowered = text.lower()
        for keyword, axis in self.keyword_axes.items():
            if keyword.lower() in lowered:
                return unit_axis_vector(axis, self.dim)
        return deterministic_vector(text, self.dim)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.document_batches.append(list(texts))
        return [self._vector_for(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        self.queries.append(text)
        return self._vector_for(text)


class RecordingFakeChatModel(BaseChatModel):
    """Fake LangChain chat model supporting structured output, plain generation, and streaming."""

    reply: str = "Mocked grounded answer [1]."
    stream_chunks: list[str] | None = None
    fail_stream: bool = False
    structured_reply: BaseModel | dict[str, Any] | None = None
    structured_replies_by_schema: dict[str, list[Any]] | None = None
    received_messages: list[list[BaseMessage]] = []

    @property
    def _llm_type(self) -> str:
        return "recording-fake-chat-model"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.received_messages.append(list(messages))
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=self.reply))])

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        self.received_messages.append(list(messages))
        if self.fail_stream:
            raise RuntimeError("Simulated LLM streaming failure")

        parts = (
            list(self.stream_chunks)
            if self.stream_chunks is not None
            else [f"{word} " for word in self.reply.split()[:-1]] + [self.reply.split()[-1]]
        )
        for part in parts:
            yield ChatGenerationChunk(message=AIMessageChunk(content=part))

    def with_structured_output(self, schema: Any, **kwargs: Any) -> Runnable:
        """Return a Runnable that records rendered messages and emits a structured Pydantic object."""
        schema_name = getattr(schema, "__name__", str(schema))

        def _invoke(prompt_value: Any) -> Any:
            messages = (
                prompt_value.to_messages() if hasattr(prompt_value, "to_messages") else list(prompt_value)
            )
            self.received_messages.append(list(messages))
            if self.structured_replies_by_schema and schema_name in self.structured_replies_by_schema:
                queue = self.structured_replies_by_schema[schema_name]
                if queue:
                    return queue.pop(0) if len(queue) > 1 else queue[0]
            if self.structured_reply is not None:
                return self.structured_reply
            return schema.model_validate(
                {
                    "found": True,
                    "answer": self.reply,
                    "cited_passages": [1],
                }
            )

        return RunnableLambda(_invoke)


class _InMemoryPipeline:
    """Async Redis pipeline fake supporting `lpush`, `ltrim`, `expire`, and `execute`."""

    def __init__(self, redis: InMemoryRedis) -> None:
        self._redis = redis
        self._ops: list[tuple[str, tuple[Any, ...]]] = []

    async def __aenter__(self) -> _InMemoryPipeline:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None

    def lpush(self, key: str, *values: str) -> _InMemoryPipeline:
        self._ops.append(("lpush", (key, values)))
        return self

    def ltrim(self, key: str, start: int, stop: int) -> _InMemoryPipeline:
        self._ops.append(("ltrim", (key, start, stop)))
        return self

    def expire(self, key: str, ttl_seconds: int) -> _InMemoryPipeline:
        self._ops.append(("expire", (key, ttl_seconds)))
        return self

    async def execute(self) -> list[Any]:
        if self._redis.fail_cache:
            raise ConnectionError("Redis pipeline unavailable")
        results: list[Any] = []
        for op, args in self._ops:
            if op == "lpush":
                key, values = args
                bucket = self._redis.lists.setdefault(key, [])
                for val in values:
                    bucket.insert(0, val)
                results.append(len(bucket))
            elif op == "ltrim":
                key, start, stop = args
                bucket = self._redis.lists.get(key, [])
                end = None if stop == -1 else stop + 1
                self._redis.lists[key] = bucket[start:end]
                results.append(True)
            elif op == "expire":
                key, ttl_seconds = args
                self._redis.ttls[key] = ttl_seconds
                results.append(True)
        self._ops.clear()
        return results


class InMemoryRedis:
    """Deterministic async in-memory Redis fake for offline unit tests."""

    def __init__(self, *, fail_ping: bool = False, fail_cache: bool = False) -> None:
        self.fail_ping = fail_ping
        self.fail_cache = fail_cache
        self.kv: dict[str, str] = {}
        self.lists: dict[str, list[str]] = {}
        self.ttls: dict[str, int] = {}

    @property
    def version(self) -> int:
        raw = self.kv.get("rag:corpus_version")
        return int(raw) if raw is not None else 0

    async def ping(self) -> bool:
        if self.fail_ping:
            raise ConnectionError("Redis unreachable")
        return True

    async def get(self, key: str) -> str | None:
        if self.fail_cache:
            raise ConnectionError("Redis cache unavailable")
        return self.kv.get(key)

    async def incr(self, key: str) -> int:
        current = int(self.kv.get(key, "0")) + 1
        self.kv[key] = str(current)
        return current

    async def lrange(self, key: str, start: int, stop: int) -> list[str]:
        if self.fail_cache:
            raise ConnectionError("Redis cache unavailable")
        bucket = self.lists.get(key, [])
        end = None if stop == -1 else stop + 1
        return list(bucket[start:end])

    def pipeline(self, transaction: bool = True) -> _InMemoryPipeline:  # noqa: ARG002
        return _InMemoryPipeline(self)
