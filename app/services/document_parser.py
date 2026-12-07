"""PDF, DOCX, and text document parser with MIME validation and PII scrubbing."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

from docx import Document
from pypdf import PdfReader

from app.config import ALLOWED_DOCUMENT_EXTENSIONS
from app.security import mask_pii, sanitize_text, validate_attachment_mime


def chunk_text(text: str, chunk_size: int = 450, overlap: int = 60) -> list[str]:
    """Split text into overlapping word-boundary chunks for Vector Store indexing."""
    words = text.split()
    if not words:
        return []
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for word in words:
        if current and current_len + len(word) + 1 > chunk_size:
            chunk_str = " ".join(current)
            chunks.append(chunk_str)
            # Keep trailing overlap words
            tail_words: list[str] = []
            tail_len = 0
            for w in reversed(current):
                if tail_len + len(w) + 1 > overlap:
                    break
                tail_words.insert(0, w)
                tail_len += len(w) + 1
            current = tail_words
            current_len = sum(len(w) + 1 for w in current)
        current.append(word)
        current_len += len(word) + 1

    if current:
        chunks.append(" ".join(current))
    return chunks


def parse_document_bytes(
    content: bytes,
    filename: str,
    mime_type: str | None = None,
) -> dict[str, Any]:
    """Validate MIME/extension, extract text from PDF/DOCX/TXT, and scrub PII."""
    validate_attachment_mime(mime_type, filename)
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_DOCUMENT_EXTENSIONS:
        raise ValueError(
            f"Unsupported file extension '{ext}'. Allowed: {', '.join(sorted(ALLOWED_DOCUMENT_EXTENSIONS))}"
        )
    if not content:
        raise ValueError("Uploaded file is empty.")

    raw_text = ""
    if ext == ".pdf":
        reader = PdfReader(io.BytesIO(content))
        pages = [page.extract_text() or "" for page in reader.pages]
        raw_text = "\n".join(pages)
    elif ext == ".docx":
        doc = Document(io.BytesIO(content))
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        raw_text = "\n".join(paragraphs)
    else:
        raw_text = content.decode("utf-8", errors="replace")

    sanitized = sanitize_text(raw_text, scrub_pii=False)
    scrubbed_text, pii_counts = mask_pii(sanitized)
    if not scrubbed_text.strip():
        raise ValueError("No readable text could be extracted from the uploaded file.")

    chunks = chunk_text(scrubbed_text)
    return {
        "filename": Path(filename).name,
        "extension": ext,
        "scrubbed_text": scrubbed_text,
        "pii_redacted": sum(pii_counts.values()),
        "pii_counts": pii_counts,
        "chunks": chunks,
        "chunk_count": len(chunks),
    }
