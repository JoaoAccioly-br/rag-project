"""Unit tests for document loading, chunking, prefixing, batching, and config invariants."""

from __future__ import annotations

import uuid
from pathlib import Path

import pymupdf
import pytest
from pydantic import ValidationError

from app.core.config import Settings
from app.services.ingestion import (
    UnsupportedFileTypeError,
    chunk_documents,
    compute_sha256,
    embed_texts_in_batches,
    load_file,
    save_upload_bytes,
    validate_extension,
)
from tests.conftest import RecordingFakeEmbeddings


def test_validate_extension_accepts_pdf_and_md_case_insensitively() -> None:
    assert validate_extension("manual.pdf") == ".pdf"
    assert validate_extension("README.MD") == ".md"


@pytest.mark.parametrize("bad_name", ["notes.txt", "archive.zip", "no_extension", ""])
def test_validate_extension_rejects_unsupported_types(bad_name: str) -> None:
    with pytest.raises(UnsupportedFileTypeError):
        validate_extension(bad_name)


def test_save_upload_bytes_uses_document_uuid_preventing_path_traversal(tmp_path: Path) -> None:
    doc_id = uuid.uuid4()
    saved = save_upload_bytes(tmp_path, doc_id, ".md", b"# Safe Content")

    assert saved.parent == tmp_path
    assert saved.name == f"{doc_id}.md"
    assert saved.read_bytes() == b"# Safe Content"


def test_load_markdown_file_preserves_original_source_name(tmp_path: Path) -> None:
    disk_file = tmp_path / "random-uuid.md"
    disk_file.write_text("# Aurora X2\nError E04 means transport clip detected.", encoding="utf-8")

    docs = load_file(disk_file, source_name="aurora_x2_manual.md")
    assert len(docs) == 1
    assert docs[0].metadata == {"source": "aurora_x2_manual.md"}
    assert "Error E04" in docs[0].page_content


def test_load_pdf_extracts_1_based_pages_and_skips_blank_pages(tmp_path: Path) -> None:
    pdf_path = tmp_path / "sample.pdf"
    with pymupdf.open() as pdf:
        page1 = pdf.new_page()
        page1.insert_text((72, 72), "Page one warranty details.")
        pdf.new_page()  # intentionally blank page 2
        page3 = pdf.new_page()
        page3.insert_text((72, 72), "Page three error codes.")
        pdf.save(pdf_path)

    docs = load_file(pdf_path, source_name="manual.pdf")
    assert len(docs) == 2
    assert docs[0].metadata == {"source": "manual.pdf", "page": 1}
    assert "warranty" in docs[0].page_content
    assert docs[1].metadata == {"source": "manual.pdf", "page": 3}
    assert "error codes" in docs[1].page_content


def test_chunk_documents_preserves_metadata_and_assigns_sequential_indexes(tmp_path: Path) -> None:
    md_path = tmp_path / "long.md"
    md_path.write_text("\n\n".join(f"Paragraph {i}: " + ("word " * 40) for i in range(6)), encoding="utf-8")
    docs = load_file(md_path, source_name="long.md")

    chunks = chunk_documents(docs, chunk_size=300, chunk_overlap=50)
    assert len(chunks) > 2
    assert [c.metadata["chunk_index"] for c in chunks] == list(range(len(chunks)))
    assert all(c.metadata["source"] == "long.md" for c in chunks)


async def test_embed_texts_in_batches_uses_embeddinggemma_title_prefix_and_respects_batch_size() -> None:
    embedder = RecordingFakeEmbeddings(dim=768)
    texts = [f"chunk {i}" for i in range(5)]

    vectors = await embed_texts_in_batches(
        embedder=embedder,
        texts=texts,
        batch_size=2,
        expected_dimension=768,
        title="aurora_x2_manual.md",
        embedding_model="embeddinggemma-2",
    )

    assert len(vectors) == 5
    # 5 items with batch_size=2 -> batches of [2, 2, 1]
    assert [len(batch) for batch in embedder.document_batches] == [2, 2, 1]
    flattened = [item for batch in embedder.document_batches for item in batch]
    assert flattened == [f"title: aurora_x2_manual.md | text: {t}" for t in texts]


async def test_embed_texts_in_batches_supports_nomic_and_custom_prefix_override() -> None:
    nomic_embedder = RecordingFakeEmbeddings(dim=768)
    await embed_texts_in_batches(
        embedder=nomic_embedder,
        texts=["alpha"],
        batch_size=4,
        embedding_model="nomic-embed-text",
    )
    assert nomic_embedder.document_batches == [["search_document: alpha"]]

    custom_embedder = RecordingFakeEmbeddings(dim=768)
    await embed_texts_in_batches(
        embedder=custom_embedder,
        texts=["alpha"],
        batch_size=4,
        embedding_model="embeddinggemma-2",
        doc_prefix="custom: ",
    )
    assert custom_embedder.document_batches == [["custom: alpha"]]


async def test_embed_texts_raises_on_dimension_mismatch() -> None:
    embedder = RecordingFakeEmbeddings(dim=512)

    with pytest.raises(ValueError, match="Embedding dimension mismatch"):
        await embed_texts_in_batches(
            embedder=embedder,
            texts=["hello"],
            batch_size=4,
            expected_dimension=768,
        )


def test_settings_rejects_chunk_overlap_gte_chunk_size() -> None:
    with pytest.raises(ValidationError, match="CHUNK_OVERLAP"):
        Settings(chunk_size=200, chunk_overlap=200)


def test_compute_sha256_is_deterministic_and_content_sensitive() -> None:
    h1 = compute_sha256(b"hello rag")
    h2 = compute_sha256(b"hello rag")
    h3 = compute_sha256(b"hello rag!")

    assert len(h1) == 64
    assert h1 == h2
    assert h1 != h3
