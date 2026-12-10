"""Document ingestion pipeline: deduplicate -> save -> load -> chunk -> embed -> store.

Phase 3 System Design highlights:
  1. SHA-256 content deduplication: hashes raw upload bytes BEFORE saving to disk or
     enqueuing work.
     - Existing `READY` / `PENDING` / `PROCESSING` match -> raises `DuplicateDocumentError`
       so `POST /documents` returns `409 Conflict` with the existing document's ID & status.
     - Existing `FAILED` match -> resets the row to `PENDING` so a transient past outage
       never permanently locks out a file.
     - Concurrent duplicate race -> PostgreSQL's `UNIQUE(file_hash)` raises `IntegrityError`,
       the loser cleans up its temp disk file, and raises `DuplicateDocumentError` pointing to
       the winning row.
  2. Idempotent background execution: `process_document(...)` runs inside the ARQ worker,
     clears any stale chunks for `document.id` inside the final atomic commit transaction,
     and guards against documents deleted mid-flight.
  3. Safe deletion ordering: `delete_document_and_file(...)` deletes the PostgreSQL row
     first (`ON DELETE CASCADE` removes chunks atomically), then unlinks the disk file.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import uuid
from pathlib import Path

import pymupdf
from langchain_core.documents import Document as LCDocument
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sqlalchemy import delete, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.core.providers import format_document_text
from app.models.db import Document, DocumentChunk, DocumentStatus

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = frozenset({".pdf", ".md"})


class UnsupportedFileTypeError(ValueError):
    """Raised when an uploaded file does not have a supported extension (.pdf, .md)."""


class EmptyDocumentError(ValueError):
    """Raised when a file produces zero extractable text chunks (e.g. blank/scanned PDF)."""


class DuplicateDocumentError(Exception):
    """Raised when an upload matches an existing READY, PENDING, or PROCESSING file hash."""

    def __init__(self, existing_document: Document) -> None:
        self.existing_document = existing_document
        super().__init__(
            f"Document '{existing_document.filename}' already exists with status "
            f"{existing_document.status} (id={existing_document.id})."
        )


class DocumentNotFoundError(LookupError):
    """Raised when a requested document ID does not exist in PostgreSQL."""

    def __init__(self, document_id: uuid.UUID) -> None:
        self.document_id = document_id
        super().__init__(f"Document {document_id} not found.")


def compute_sha256(content: bytes) -> str:
    """Compute a deterministic SHA-256 hex digest of raw file bytes."""
    return hashlib.sha256(content).hexdigest()


def validate_extension(filename: str) -> str:
    """Validate and return the normalized lowercase file extension."""
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise UnsupportedFileTypeError(
            f"Unsupported file type '{suffix or '(none)'}'. Allowed types: {supported}."
        )
    return suffix


def save_upload_bytes(storage_dir: Path, document_id: uuid.UUID, suffix: str, content: bytes) -> Path:
    """Persist uploaded bytes using the document UUID as the disk filename.

    Security lesson: NEVER build a filesystem path from the user-supplied filename
    (e.g. `../../etc/cron.d/evil`). Using `{document_id}{suffix}` prevents path traversal
    and filename collisions while keeping the original name safely in PostgreSQL.
    """
    storage_dir.mkdir(parents=True, exist_ok=True)
    destination = storage_dir / f"{document_id}{suffix}"
    destination.write_bytes(content)
    return destination


def unlink_if_exists(path: Path) -> None:
    """Remove a physical file if present, ignoring already-deleted paths."""
    try:
        path.unlink(missing_ok=True)
    except OSError as exc:
        logger.warning("Failed to delete physical file %s: %s", path, exc)


def load_file(path: Path, source_name: str) -> list[LCDocument]:
    """Extract text and citation metadata into LangChain `Document` objects.

    We call `pymupdf` directly rather than `langchain-community`'s loader because
    `langchain-community` is being sunset and the direct call is only ~10 lines.
    """
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        # One Document per non-blank page so every downstream chunk retains its 1-based page number.
        with pymupdf.open(path) as pdf:
            docs: list[LCDocument] = []
            for page_idx, page in enumerate(pdf):
                text = page.get_text()
                if text.strip():
                    docs.append(
                        LCDocument(
                            page_content=text,
                            metadata={"source": source_name, "page": page_idx + 1},
                        )
                    )
            return docs

    if suffix == ".md":
        text = path.read_text(encoding="utf-8")
        if not text.strip():
            return []
        return [LCDocument(page_content=text, metadata={"source": source_name})]

    raise UnsupportedFileTypeError(f"Unsupported file type: {suffix}")


def chunk_documents(
    docs: list[LCDocument],
    chunk_size: int,
    chunk_overlap: int,
) -> list[LCDocument]:
    """Split extracted Documents into overlapping chunks, preserving metadata on each chunk."""
    if not docs:
        return []
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(docs)
    for index, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = index
    return chunks


async def embed_texts_in_batches(
    embedder: Embeddings,
    texts: list[str],
    batch_size: int,
    expected_dimension: int | None = None,
    *,
    title: str | None = None,
    embedding_model: str = "embeddinggemma-2:270m",
    doc_prefix: str | None = None,
) -> list[list[float]]:
    """Embed chunk texts in bounded batches with the model's document instruction prefix.

    Batching prevents a single huge PDF (hundreds of chunks) from timing out an HTTP call
    to Ollama or spiking memory usage.
    """
    all_vectors: list[list[float]] = []
    for start in range(0, len(texts), batch_size):
        batch = [
            format_document_text(
                text,
                title=title,
                embedding_model=embedding_model,
                doc_prefix=doc_prefix,
            )
            for text in texts[start : start + batch_size]
        ]
        vectors = await embedder.aembed_documents(batch)
        if expected_dimension is not None:
            for vec in vectors:
                if len(vec) != expected_dimension:
                    raise ValueError(
                        f"Embedding dimension mismatch: expected {expected_dimension}, "
                        f"got {len(vec)}. Check EMBEDDING_MODEL and EMBEDDING_DIMENSION."
                    )
        all_vectors.extend(vectors)
    return all_vectors


async def create_document_record(
    db: AsyncSession,
    filename: str,
    content: bytes,
    storage_dir: Path,
) -> Document:
    """Validate upload, enforce SHA-256 deduplication, save bytes to disk, and persist `PENDING`."""
    suffix = validate_extension(filename)
    if not content:
        raise EmptyDocumentError("Uploaded file is empty.")

    file_hash = compute_sha256(content)
    clean_name = Path(filename).name

    # 1. Fast-path deduplication check before touching local disk.
    existing = (
        await db.execute(select(Document).where(Document.file_hash == file_hash))
    ).scalar_one_or_none()

    if existing is not None:
        if existing.status != DocumentStatus.FAILED:
            raise DuplicateDocumentError(existing)

        # Previous attempt FAILED -> allow clean retry by refreshing bytes & resetting to PENDING.
        saved_path = await asyncio.to_thread(save_upload_bytes, storage_dir, existing.id, suffix, content)
        existing.filename = clean_name
        existing.file_path = str(saved_path)
        existing.status = DocumentStatus.PENDING
        existing.error_message = None
        await db.commit()
        await db.refresh(existing)
        return existing

    # 2. New file: write to disk off the event loop, then insert into PostgreSQL.
    doc_id = uuid.uuid4()
    saved_path = await asyncio.to_thread(save_upload_bytes, storage_dir, doc_id, suffix, content)

    document = Document(
        id=doc_id,
        filename=clean_name,
        file_hash=file_hash,
        file_path=str(saved_path),
        status=DocumentStatus.PENDING,
    )
    db.add(document)
    try:
        await db.commit()
    except IntegrityError as exc:
        # Concurrency lesson: two identical uploads passed step 1 in the same millisecond;
        # PostgreSQL's `UNIQUE(file_hash)` picked a winner. Clean up our orphan file!
        await db.rollback()
        await asyncio.to_thread(unlink_if_exists, saved_path)
        winner = (
            await db.execute(select(Document).where(Document.file_hash == file_hash))
        ).scalar_one_or_none()
        if winner is not None:
            raise DuplicateDocumentError(winner) from exc
        raise

    await db.refresh(document)
    return document


async def mark_document_failed(db: AsyncSession, document: Document, error_message: str) -> Document:
    """Persist a `FAILED` status and diagnostic error message for a document."""
    document.status = DocumentStatus.FAILED
    document.error_message = error_message
    db.add(document)
    await db.commit()
    await db.refresh(document)
    return document


async def process_document(
    db: AsyncSession,
    document: Document,
    embedder: Embeddings,
    settings: Settings,
    *,
    mark_failed_on_error: bool = True,
) -> tuple[Document, int] | None:
    """Run extraction, chunking, embedding, and idempotent atomic chunk storage for a Document.

    Returns `(document, chunk_count)` on success, or `None` if the document was deleted
    while processing was in flight.
    """
    document.status = DocumentStatus.PROCESSING
    document.error_message = None
    await db.commit()

    try:
        # `pymupdf` parsing and text splitting are CPU-bound -> run off the asyncio event loop.
        extracted_docs = await asyncio.to_thread(
            load_file,
            Path(document.file_path),
            document.filename,
        )
        chunks = await asyncio.to_thread(
            chunk_documents,
            extracted_docs,
            settings.chunk_size,
            settings.chunk_overlap,
        )
        if not chunks:
            raise EmptyDocumentError(
                f"No extractable text found in '{document.filename}'. "
                "If this is a scanned PDF, OCR is required before ingestion."
            )

        vectors = await embed_texts_in_batches(
            embedder=embedder,
            texts=[chunk.page_content for chunk in chunks],
            batch_size=settings.embedding_batch_size,
            expected_dimension=settings.embedding_dimension,
            title=document.filename,
            embedding_model=settings.embedding_model,
            doc_prefix=settings.embedding_doc_prefix,
        )

        # Guard against concurrent DELETE while Ollama was busy embedding a large PDF.
        current_doc = await db.get(Document, document.id)
        if current_doc is None:
            logger.info("Document %s was deleted mid-ingestion; discarding chunks.", document.id)
            return None

        # Idempotent atomic transaction: clear any leftover chunks from an interrupted attempt,
        # insert all new chunks, and transition status -> READY together.
        await db.execute(delete(DocumentChunk).where(DocumentChunk.document_id == current_doc.id))
        chunk_rows = [
            DocumentChunk(
                document_id=current_doc.id,
                chunk_index=chunk.metadata["chunk_index"],
                content=chunk.page_content,
                chunk_metadata=dict(chunk.metadata),
                embedding=vector,
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        db.add_all(chunk_rows)
        current_doc.status = DocumentStatus.READY
        current_doc.error_message = None
        await db.commit()
        await db.refresh(current_doc)
        return current_doc, len(chunk_rows)

    except Exception as exc:
        await db.rollback()
        if mark_failed_on_error:
            existing = await db.get(Document, document.id)
            if existing is not None:
                await mark_document_failed(db, existing, str(exc))
        raise


async def get_document_with_chunk_count(
    db: AsyncSession,
    document_id: uuid.UUID,
) -> tuple[Document, int]:
    """Fetch a single Document and its indexed chunk count, or raise `DocumentNotFoundError`."""
    stmt = (
        select(Document, func.count(DocumentChunk.id).label("chunk_count"))
        .outerjoin(DocumentChunk, DocumentChunk.document_id == Document.id)
        .where(Document.id == document_id)
        .group_by(Document.id)
    )
    row = (await db.execute(stmt)).one_or_none()
    if row is None:
        raise DocumentNotFoundError(document_id)
    doc, chunk_count = row
    return doc, int(chunk_count)


async def delete_document_and_file(db: AsyncSession, document_id: uuid.UUID) -> Path:
    """Safely remove a document from PostgreSQL (cascading chunks) and then unlink its disk file.

    Ordering rule: ALWAYS commit the DB deletion BEFORE deleting the physical file so a DB
    failure can never leave a live database row pointing at a deleted file on disk.
    """
    document = await db.get(Document, document_id)
    if document is None:
        raise DocumentNotFoundError(document_id)

    file_path = Path(document.file_path)
    await db.delete(document)
    await db.commit()

    await asyncio.to_thread(unlink_if_exists, file_path)
    return file_path


async def ingest_upload(
    db: AsyncSession,
    filename: str,
    content: bytes,
    embedder: Embeddings,
    settings: Settings,
) -> tuple[Document, int]:
    """Synchronous helper (retained for tests / CLI scripts that run ingestion inline)."""
    document = await create_document_record(
        db=db,
        filename=filename,
        content=content,
        storage_dir=settings.storage_dir,
    )
    result = await process_document(
        db=db,
        document=document,
        embedder=embedder,
        settings=settings,
    )
    assert result is not None
    return result
