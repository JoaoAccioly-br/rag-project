"""Unit tests for pluggable LLM provider selection (`gemini`, `openai`, `ollama`) and cache isolation."""

from __future__ import annotations

import pytest
from fastapi import HTTPException
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from pydantic import ValidationError

from app.core.config import Settings
from app.core.providers import create_llm
from app.services.cache import build_cache_scope_key


def test_settings_normalizes_llm_provider_and_base_url() -> None:
    settings = Settings(
        _env_file=None,
        llm_provider=" OpenAI ",
        llm_model="gpt-4o-mini",
        openai_api_key="sk-test",
        openai_base_url="   ",
    )
    assert settings.llm_provider == "openai"
    assert settings.openai_base_url is None
    assert settings.llm_cache_id == "openai:gpt-4o-mini"


def test_settings_rejects_unknown_llm_provider() -> None:
    with pytest.raises(ValidationError, match="Unsupported LLM_PROVIDER"):
        Settings(_env_file=None, llm_provider="bedrock")


def test_create_llm_gemini_success_and_missing_key() -> None:
    valid = Settings(
        _env_file=None,
        llm_provider="gemini",
        llm_model="gemini-2.5-flash",
        google_api_key="real-test-key",
    )
    llm = create_llm(valid)
    assert isinstance(llm, ChatGoogleGenerativeAI)
    assert llm.temperature == 0

    for bad_key in ("", "your-gemini-api-key-here"):
        invalid = Settings(
            _env_file=None,
            llm_provider="gemini",
            google_api_key=bad_key,
        )
        with pytest.raises(HTTPException) as exc_info:
            create_llm(invalid)
        assert exc_info.value.status_code == 503
        assert "GOOGLE_API_KEY" in str(exc_info.value.detail)


def test_create_llm_openai_with_optional_base_url_and_missing_key() -> None:
    valid = Settings(
        _env_file=None,
        llm_provider="openai",
        llm_model="openai/gpt-4o-mini",
        openai_api_key="sk-or-test",
        openai_base_url="https://openrouter.ai/api/v1",
    )
    llm = create_llm(valid)
    assert isinstance(llm, ChatOpenAI)
    assert llm.model_name == "openai/gpt-4o-mini"
    assert llm.openai_api_base == "https://openrouter.ai/api/v1"
    assert llm.temperature == 0

    for bad_key in ("", "your-openai-api-key-here"):
        invalid = Settings(
            _env_file=None,
            llm_provider="openai",
            llm_model="gpt-4o-mini",
            openai_api_key=bad_key,
        )
        with pytest.raises(HTTPException) as exc_info:
            create_llm(invalid)
        assert exc_info.value.status_code == 503
        assert "OPENAI_API_KEY" in str(exc_info.value.detail)


def test_create_llm_ollama_works_without_any_api_key() -> None:
    settings = Settings(
        _env_file=None,
        llm_provider="ollama",
        llm_model="qwen2.5:3b",
        ollama_base_url="http://ollama:11434",
        google_api_key="",
        openai_api_key="",
    )
    llm = create_llm(settings)
    assert isinstance(llm, ChatOllama)
    assert llm.model == "qwen2.5:3b"
    assert llm.base_url == "http://ollama:11434"
    assert llm.temperature == 0


def test_cache_scope_separates_providers_sharing_same_model_name() -> None:
    """Regression: switching provider with the same model name must not collide in Redis cache."""
    ollama_settings = Settings(_env_file=None, llm_provider="ollama", llm_model="llama3.2")
    openai_settings = Settings(_env_file=None, llm_provider="openai", llm_model="llama3.2")

    ollama_key = build_cache_scope_key(
        corpus_version=1,
        document_ids=None,
        top_k=5,
        search_mode="hybrid",
        embedding_model="embeddinggemma-2:270m",
        llm_model=ollama_settings.llm_cache_id,
    )
    openai_key = build_cache_scope_key(
        corpus_version=1,
        document_ids=None,
        top_k=5,
        search_mode="hybrid",
        embedding_model="embeddinggemma-2:270m",
        llm_model=openai_settings.llm_cache_id,
    )
    assert ollama_key != openai_key
