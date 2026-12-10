"""Typed application configuration via pydantic-settings.

Phase 0 used raw `os.getenv(...)` calls scattered around a single script. In a real
backend service, centralizing configuration in a `BaseSettings` class gives us:
  1. Type coercion & validation at startup (fail fast instead of crashing mid-request).
  2. One source of truth for defaults, `.env` files, and container environment variables.
  3. Clean provider decoupling: changing `LLM_MODEL` or `EMBEDDING_MODEL` requires zero
     code changes.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Supported chat LLM backends for `LLM_PROVIDER`.
LLMProvider = Literal["gemini", "openai", "ollama"]
LLM_PROVIDERS: tuple[str, ...] = ("gemini", "openai", "ollama")

# Allowlist of PostgreSQL built-in FTS configurations -> underlying stemmer dictionaries.
# Used by migration `0002` to build our accent-insensitive `public.rag_fts` configuration
# safely without any risk of SQL injection from environment variables.
FTS_DICTIONARIES: dict[str, str] = {
    "simple": "simple",
    "english": "english_stem",
    "portuguese": "portuguese_stem",
    "spanish": "spanish_stem",
    "german": "german_stem",
    "dutch": "dutch_stem",
    "french": "french_stem",
    "italian": "italian_stem",
}

# Name of the custom accent-insensitive PostgreSQL text search config created in migration 0002.
FTS_CONFIG_NAME = "public.rag_fts"


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",  # allow docker-compose vars like POSTGRES_USER in `.env`
    )

    # --- LLM (pluggable: Gemini, OpenAI / OpenAI-compatible, or local Ollama) ---
    llm_provider: LLMProvider = "gemini"
    llm_model: str = "gemini-2.5-flash"
    google_api_key: str = ""
    openai_api_key: str = ""
    openai_base_url: str | None = None

    # --- Embeddings (local via Ollama) ---
    # Default: `embeddinggemma-2:270m` (768d, fast text-only CPU variant, 100+ languages).
    # Switching to `embeddinggemma-2`, `nomic-embed-text`, or `bge-m3` automatically adjusts
    # task prefixes in `app/core/providers.py`, or you can override them explicitly below.
    ollama_base_url: str = "http://localhost:11434"
    embedding_model: str = "embeddinggemma-2:270m"
    embedding_dimension: int = Field(default=768, gt=0)
    embedding_batch_size: int = Field(default=32, gt=0)
    embedding_doc_prefix: str | None = None
    embedding_query_prefix: str | None = None

    # --- PostgreSQL + pgvector ---
    # Uses the psycopg v3 dialect (`postgresql+psycopg://`), which works for both
    # async runtime queries and Alembic migrations with a single driver.
    database_url: str = "postgresql+psycopg://rag:rag@localhost:5433/rag"

    # --- Redis ---
    redis_url: str = "redis://localhost:6379/0"

    # --- Storage & Chunking ---
    storage_dir: Path = Path("./storage")
    chunk_size: int = Field(default=800, gt=0)
    chunk_overlap: int = Field(default=150, ge=0)
    max_upload_mb: int = Field(default=25, gt=0)

    # --- Hybrid Search (Phase 2: PostgreSQL FTS + RRF) ---
    # Defaulting to "simple" (paired with `unaccent` in `public.rag_fts`) gives accent-insensitive
    # lexical search across English, Portuguese, Spanish, German, and Dutch simultaneously,
    # while vector embeddings handle stemming, synonyms, and cross-lingual semantics.
    fts_language: str = "simple"
    rrf_k: int = Field(default=60, gt=0)

    # --- Async Worker & Resilience (Phase 3: Redis + ARQ) ---
    worker_max_tries: int = Field(default=3, ge=1)
    worker_job_timeout_seconds: int = Field(default=600, gt=0)
    stuck_pending_seconds: int = Field(default=120, gt=0)
    stuck_processing_seconds: int = Field(default=600, gt=0)

    # --- Semantic Cache (Phase 4: Redis vector similarity cache) ---
    semantic_cache_enabled: bool = True
    semantic_cache_threshold: float = Field(default=0.92, gt=0.0, le=1.0)
    semantic_cache_ttl_seconds: int = Field(default=3600, gt=0)
    semantic_cache_max_entries_per_scope: int = Field(default=200, gt=0)

    # --- Agentic RAG Guardrails (Phase 5: LangGraph) ---
    agent_max_retries: int = Field(default=2, ge=0, le=5)
    agent_timeout_seconds: float = Field(default=30.0, gt=0.0)

    @field_validator("llm_provider", mode="before")
    @classmethod
    def validate_llm_provider(cls, value: str) -> str:
        if not isinstance(value, str):
            raise ValueError(f"LLM_PROVIDER must be a string. Allowed values: {', '.join(LLM_PROVIDERS)}.")
        normalized = value.strip().lower()
        if normalized not in LLM_PROVIDERS:
            allowed = ", ".join(LLM_PROVIDERS)
            raise ValueError(f"Unsupported LLM_PROVIDER '{value}'. Allowed values: {allowed}.")
        return normalized

    @field_validator("openai_base_url", mode="before")
    @classmethod
    def normalize_openai_base_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = str(value).strip()
        return stripped or None

    @property
    def llm_cache_id(self) -> str:
        """Canonical `provider:model` identifier used to namespace semantic cache buckets."""
        return f"{self.llm_provider}:{self.llm_model}"

    @field_validator("fts_language")
    @classmethod
    def validate_fts_language(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized not in FTS_DICTIONARIES:
            allowed = ", ".join(sorted(FTS_DICTIONARIES))
            raise ValueError(f"Unsupported FTS_LANGUAGE '{value}'. Allowed values: {allowed}.")
        return normalized

    @model_validator(mode="after")
    def validate_chunking(self) -> Settings:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be strictly smaller than CHUNK_SIZE")
        return self


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance so `.env` is parsed once per process."""
    return Settings()
