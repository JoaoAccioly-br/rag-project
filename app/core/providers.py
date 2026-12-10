"""Decoupled factories and FastAPI dependencies for Embeddings and LLM providers.

Why isolate provider instantiation here?
  1. Services (`ingestion.py`, `retrieval.py`, `rag_chain.py`) depend only on LangChain's
     abstract base classes (`Embeddings` and `BaseChatModel`), never directly on
     `OllamaEmbeddings` or `ChatGoogleGenerativeAI`.
  2. Switching providers (e.g., Ollama -> OpenAI embeddings, Gemini -> Claude/vLLM) only
     touches this file + `.env`.
  3. Tests can override `get_embeddings` and `get_llm` via `app.dependency_overrides` with
     deterministic fakes — testing the entire API at $0 API cost and in milliseconds.
"""

from __future__ import annotations

from fastapi import HTTPException, Request, status
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_openai import ChatOpenAI

from app.core.config import Settings

_GEMINI_PLACEHOLDER_KEY = "your-gemini-api-key-here"
_OPENAI_PLACEHOLDER_KEY = "your-openai-api-key-here"


def resolve_embedding_prefixes(
    embedding_model: str,
    *,
    doc_prefix: str | None = None,
    query_prefix: str | None = None,
) -> tuple[str, str]:
    """Return `(doc_prefix_template, query_prefix)` for the configured embedding model.

    Different asymmetric embedding models were trained with different instruction prefixes:
      - `embeddinggemma` / `embeddinggemma-2`:
          doc   -> "title: {title} | text: "
          query -> "task: search result | query: "
      - `nomic-embed-text`:
          doc   -> "search_document: "
          query -> "search_query: "
      - Symmetric/other models (e.g. `bge-m3`): no prefix unless overridden via `.env`.
    """
    normalized = embedding_model.strip().lower()
    if normalized.startswith("embeddinggemma"):
        default_doc = "title: {title} | text: "
        default_query = "task: search result | query: "
    elif normalized.startswith("nomic-embed"):
        default_doc = "search_document: "
        default_query = "search_query: "
    else:
        default_doc = ""
        default_query = ""

    return (
        default_doc if doc_prefix is None else doc_prefix,
        default_query if query_prefix is None else query_prefix,
    )


def format_document_text(
    content: str,
    *,
    title: str | None = None,
    embedding_model: str = "embeddinggemma-2",
    doc_prefix: str | None = None,
) -> str:
    """Apply the model-appropriate document instruction prefix before embedding a chunk."""
    template, _ = resolve_embedding_prefixes(embedding_model, doc_prefix=doc_prefix)
    prefix = template.replace("{title}", title or "none") if "{title}" in template else template
    return prefix + content


def format_query_text(
    question: str,
    *,
    embedding_model: str = "embeddinggemma-2",
    query_prefix: str | None = None,
) -> str:
    """Apply the model-appropriate query instruction prefix before embedding a question."""
    _, prefix = resolve_embedding_prefixes(embedding_model, query_prefix=query_prefix)
    return prefix + question


def create_embeddings(settings: Settings) -> Embeddings:
    """Instantiate the configured embeddings provider (Ollama `embeddinggemma-2` by default)."""
    return OllamaEmbeddings(
        model=settings.embedding_model,
        base_url=settings.ollama_base_url,
    )


def create_llm(settings: Settings) -> BaseChatModel:
    """Instantiate the configured chat LLM provider (`gemini`, `openai`, or `ollama`).

    Temperature is set to 0 so RAG answers stay factual and grounded in the retrieved
    passages rather than creative.

    Supported `LLM_PROVIDER` values:
      - `gemini`: Google Gemini via `ChatGoogleGenerativeAI` (requires `GOOGLE_API_KEY`).
      - `openai`: OpenAI or any OpenAI-compatible endpoint (OpenRouter, Groq, Mistral,
        vLLM, LM Studio) via `ChatOpenAI` + optional `OPENAI_BASE_URL` (requires `OPENAI_API_KEY`).
      - `ollama`: 100% local LLM via `ChatOllama` at `OLLAMA_BASE_URL` (zero API keys needed).
    """
    provider = settings.llm_provider

    if provider == "gemini":
        if not settings.google_api_key or settings.google_api_key == _GEMINI_PLACEHOLDER_KEY:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=(
                    "GOOGLE_API_KEY is not configured. Set it in your .env file, or switch "
                    "LLM_PROVIDER to 'ollama' (local, no key) or 'openai' before calling /ask."
                ),
            )
        return ChatGoogleGenerativeAI(
            model=settings.llm_model,
            google_api_key=settings.google_api_key,
            temperature=0,
        )

    if provider == "openai":
        if not settings.openai_api_key or settings.openai_api_key == _OPENAI_PLACEHOLDER_KEY:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=(
                    "OPENAI_API_KEY is not configured. Set it in your .env file (or use any "
                    "non-empty placeholder like 'local' for unauthenticated OpenAI-compatible "
                    "servers via OPENAI_BASE_URL) before calling /ask."
                ),
            )
        return ChatOpenAI(
            model=settings.llm_model,
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
            temperature=0,
        )

    if provider == "ollama":
        return ChatOllama(
            model=settings.llm_model,
            base_url=settings.ollama_base_url,
            temperature=0,
        )

    raise HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail=f"Unsupported LLM_PROVIDER: {provider}",
    )


def get_embeddings(request: Request) -> Embeddings:
    """FastAPI dependency returning the cached Embeddings client."""
    embeddings: Embeddings = request.app.state.embeddings
    return embeddings


def get_llm(request: Request) -> BaseChatModel:
    """FastAPI dependency returning the cached LLM client (created lazily on first /ask).

    Lazy creation ensures `/health` and `/documents` still work even if `GOOGLE_API_KEY`
    hasn't been set yet.
    """
    llm: BaseChatModel | None = getattr(request.app.state, "llm", None)
    if llm is None:
        llm = create_llm(request.app.state.settings)
        request.app.state.llm = llm
    return llm
