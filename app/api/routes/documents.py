"""Document lifecycle endpoints: async upload, listing, status polling, and deletion.

Phase 3 System Design flow:
  - `POST /documents`: validates, checks SHA-256 deduplication (`409 Conflict` if already
    READY/PENDING/PROCESSING; auto-retries if previously FAILED), saves file + `PENDING`
    row, enqueues on Redis/ARQ, and returns `202 Accepted` immediately (~50 ms).
  - `GET /documents`: lists all documents + chunk counts in one SQL query (no N+1).
  - `GET /documents/{id}/status`: lightweight status polling for background jobs.
  - `DELETE /documents/{id}`: deletes DB row + chunks (cascade), unlinks physical file,
    and increments `rag:corpus_version` in Redis (`204 No Content`).
"""

from __future__ import annotations

import logging
import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, File, HTTPException, Request, Response, UploadFile, status
from redis.asyncio import Redis
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.core.database import get_db
from app.core.redis import ArqJobQueue, bump_corpus_version, get_job_queue, get_redis
from app.models.db import Document, DocumentChunk, DocumentStatus
from app.models.schemas import DocumentListResponse, DocumentResponse, DocumentStatusResponse
from app.services.ingestion import (
    DocumentNotFoundError,
    DuplicateDocumentError,
    EmptyDocumentError,
    UnsupportedFileTypeError,
    create_document_record,
    delete_document_and_file,
    get_document_with_chunk_count,
    mark_document_failed,
    validate_extension,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post("", response_model=DocumentResponse, status_code=status.HTTP_202_ACCEPTED)
async def upload_document(
    request: Request,
    file: Annotated[UploadFile, File(description="PDF (.pdf) or Markdown (.md) file to index")],
    db: Annotated[AsyncSession, Depends(get_db)],
    job_queue: Annotated[ArqJobQueue, Depends(get_job_queue)],
) -> DocumentResponse:
    """Validate, deduplicate by SHA-256, persist, and enqueue async ingestion (`202 Accepted`)."""
    settings: Settings = request.app.state.settings
    filename = file.filename or ""

    try:
        validate_extension(filename)
    except UnsupportedFileTypeError as exc:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=str(exc),
        ) from exc

    max_bytes = settings.max_upload_mb * 1024 * 1024
    content = await file.read(max_bytes + 1)
    if len(content) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"File exceeds the {settings.max_upload_mb} MB upload limit.",
        )

    try:
        document = await create_document_record(
            db=db,
            filename=filename,
            content=content,
            storage_dir=settings.storage_dir,
        )
    except EmptyDocumentError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except DuplicateDocumentError as exc:
        existing = exc.existing_document
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "message": str(exc),
                "document_id": str(existing.id),
                "filename": existing.filename,
                "status": str(existing.status),
            },
        ) from exc

    # Dual-write resilience: if Redis is down right after committing PENDING to PostgreSQL,
    # explicitly record the failure so the caller gets an honest 503 and can cleanly retry.
    try:
        await job_queue.enqueue_ingestion(document.id)
    except Exception as exc:
        logger.error("Failed to enqueue ingestion job for document %s: %s", document.id, exc)
        await mark_document_failed(db, document, f"Queue enqueue failed: {exc}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Document saved, but background queue is unavailable: {exc}",
        ) from exc

    return DocumentResponse(
        id=document.id,
        filename=document.filename,
        file_hash=document.file_hash,
        status=DocumentStatus(document.status),
        chunk_count=0,
        error_message=document.error_message,
        created_at=document.created_at,
        updated_at=document.updated_at,
    )


@router.get("", response_model=DocumentListResponse)
async def list_documents(db: Annotated[AsyncSession, Depends(get_db)]) -> DocumentListResponse:
    """List all registered documents with their indexed chunk counts (single JOIN, no N+1)."""
    stmt = (
        select(Document, func.count(DocumentChunk.id).label("chunk_count"))
        .outerjoin(DocumentChunk, DocumentChunk.document_id == Document.id)
        .group_by(Document.id)
        .order_by(Document.created_at.desc())
    )
    rows = (await db.execute(stmt)).all()

    items = [
        DocumentResponse(
            id=doc.id,
            filename=doc.filename,
            file_hash=doc.file_hash,
            status=DocumentStatus(doc.status),
            chunk_count=int(chunk_count),
            error_message=doc.error_message,
            created_at=doc.created_at,
            updated_at=doc.updated_at,
        )
        for doc, chunk_count in rows
    ]
    return DocumentListResponse(items=items, total=len(items))


@router.get("/{document_id}/status", response_model=DocumentStatusResponse)
async def get_document_status(
    document_id: uuid.UUID,
    db: Annotated[AsyncSession, Depends(get_db)],
) -> DocumentStatusResponse:
    """Return the current ingestion status and indexed chunk count for a document."""
    try:
        doc, chunk_count = await get_document_with_chunk_count(db, document_id)
    except DocumentNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    return DocumentStatusResponse(
        id=doc.id,
        filename=doc.filename,
        status=DocumentStatus(doc.status),
        chunk_count=chunk_count,
        error_message=doc.error_message,
        created_at=doc.created_at,
        updated_at=doc.updated_at,
    )


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(
    document_id: uuid.UUID,
    db: Annotated[AsyncSession, Depends(get_db)],
    redis: Annotated[Redis, Depends(get_redis)],
) -> Response:
    """Delete a document from PostgreSQL (cascading chunks), unlink its file, and bump corpus_version."""
    try:
        await delete_document_and_file(db, document_id)
    except DocumentNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    try:
        await bump_corpus_version(redis)
    except Exception as exc:
        logger.warning("Deleted document %s, but corpus_version bump failed: %s", document_id, exc)

    return Response(status_code=status.HTTP_204_NO_CONTENT)
