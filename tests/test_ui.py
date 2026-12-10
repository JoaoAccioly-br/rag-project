"""Unit & security regression tests for the FastAPI-served RAG Inspector UI."""

from __future__ import annotations

from httpx import ASGITransport, AsyncClient

from app.core.config import Settings
from app.main import create_app


def _make_app(tmp_path):
    settings = Settings(
        _env_file=None,
        llm_provider="openai",
        llm_model="gpt-4o-mini",
        google_api_key="super-secret-gemini-token",
        openai_api_key="super-secret-openai-token",
        embedding_model="embeddinggemma-2:270m",
        agent_max_retries=3,
        max_upload_mb=20,
        storage_dir=tmp_path / "storage",
    )
    return create_app(settings=settings)


async def test_root_redirects_to_ui(tmp_path) -> None:
    app = _make_app(tmp_path)
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
        follow_redirects=False,
    ) as client:
        resp = await client.get("/")
    assert resp.status_code == 307
    assert resp.headers["location"] == "/ui"


async def test_ui_html_and_static_assets_are_served(tmp_path) -> None:
    app = _make_app(tmp_path)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        html_resp = await client.get("/ui")
        css_resp = await client.get("/static/styles.css")
        js_resp = await client.get("/static/app.js")

    assert html_resp.status_code == 200
    assert "text/html" in html_resp.headers["content-type"]
    assert "RAG &amp; Agentic RAG Inspector" in html_resp.text

    assert css_resp.status_code == 200
    assert "text/css" in css_resp.headers["content-type"]

    assert js_resp.status_code == 200
    assert "javascript" in js_resp.headers["content-type"]


async def test_ui_info_exposes_runtime_metadata_without_leaking_secrets(tmp_path) -> None:
    app = _make_app(tmp_path)
    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
    ):
        resp = await client.get("/ui/info")

    assert resp.status_code == 200
    payload = resp.json()
    assert payload == {
        "llm_provider": "openai",
        "llm_model": "gpt-4o-mini",
        "embedding_model": "embeddinggemma-2:270m",
        "agent_max_retries": 3,
        "max_upload_mb": 20,
        "semantic_cache_enabled": True,
    }
    raw_text = resp.text
    assert "super-secret-gemini-token" not in raw_text
    assert "super-secret-openai-token" not in raw_text


async def test_ui_routes_stay_hidden_from_openapi_schema(tmp_path) -> None:
    app = _make_app(tmp_path)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/openapi.json")

    assert resp.status_code == 200
    paths = resp.json()["paths"]
    assert "/" not in paths
    assert "/ui" not in paths
    assert "/ui/info" not in paths
    assert "/ask" in paths
    assert "/ask/stream" in paths
    assert "/ask/agent" in paths
