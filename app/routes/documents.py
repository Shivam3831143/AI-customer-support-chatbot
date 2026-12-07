"""PDF/DOCX/TXT document ingestion and Vector Store semantic search routes."""

from __future__ import annotations

import uuid
from typing import Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile, status
from pydantic import BaseModel, Field

from app.security import get_current_user, require_roles, sanitize_text
from app.services.document_parser import parse_document_bytes

router = APIRouter(prefix="/api/documents", tags=["Documents & Vector Store"])


class DocumentSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    top_k: int = Field(default=3, ge=1, le=10)


@router.post("/upload")
async def upload_document(
    request: Request,
    file: UploadFile = File(...),
    title: str = Form(default=""),
    category: str = Form(default="knowledge_base"),
    user: dict[str, Any] = Depends(require_roles("admin", "operator", "customer")),
) -> dict[str, Any]:
    """Ingest PDF/DOCX/TXT document, scrub PII, chunk, and index into Vector Store."""
    db = request.app.state.db
    vs = request.app.state.vector_store

    if user["role"] == "customer" and category == "knowledge_base":
        category = "ticket_attachment"

    raw_bytes = await file.read()
    filename = file.filename or "upload.txt"

    try:
        parsed = parse_document_bytes(
            content=raw_bytes,
            filename=filename,
            mime_type=file.content_type,
        )
    except ValueError as exc:
        db.log_audit(
            user["user_id"],
            user["role"],
            "nlp_pipeline",
            "document_upload",
            "rejected",
            {"filename": filename, "reason": str(exc)},
        )
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    doc_id = f"doc-{uuid.uuid4().hex[:10]}"
    clean_title = sanitize_text(title) or parsed["filename"]

    added_chunks = vs.add_chunks(
        doc_id=doc_id,
        title=clean_title,
        chunks=parsed["chunks"],
        source=category,
    )

    doc_meta = db.insert_kb_document(
        doc_id=doc_id,
        title=clean_title,
        filename=parsed["filename"],
        mime_type=file.content_type or "application/octet-stream",
        chunk_count=added_chunks,
        pii_redacted=parsed["pii_redacted"],
        uploaded_by=user["email"],
        preview=parsed["scrubbed_text"],
    )

    db.insert_module_record(
        "nlp_pipeline",
        status="completed",
        details={
            "event": "document_ingested",
            "doc_id": doc_id,
            "filename": parsed["filename"],
            "chunk_count": added_chunks,
            "pii_masked_count": parsed["pii_redacted"],
        },
    )
    db.log_audit(
        user["user_id"],
        user["role"],
        "nlp_pipeline",
        "document_upload",
        "success",
        {"doc_id": doc_id, "chunks": added_chunks, "pii_redacted": parsed["pii_redacted"]},
    )

    return {
        "success": True,
        "message": f"Document '{clean_title}' parsed, PII-scrubbed, and indexed into Vector Store.",
        "document": doc_meta,
        "vector_stats": vs.stats(),
    }


@router.get("")
def list_documents(
    request: Request,
    _user: dict[str, Any] = Depends(require_roles("admin", "operator", "analyst")),
) -> dict[str, Any]:
    db = request.app.state.db
    vs = request.app.state.vector_store
    docs = db.list_kb_documents()
    return {"success": True, "count": len(docs), "documents": docs, "vector_stats": vs.stats()}


@router.post("/search")
def search_documents(
    payload: DocumentSearchRequest,
    request: Request,
    _user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    vs = request.app.state.vector_store
    matches = vs.search(sanitize_text(payload.query), top_k=payload.top_k)
    return {"success": True, "count": len(matches), "matches": matches}
