"""Ingestion pipeline: load -> clean -> chunk -> embed -> index."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from app.config import Settings
from app.rag.chunking import split_documents
from app.rag.loaders import load_document
from app.rag.vector_index import VectorIndex


@dataclass
class IngestResult:
    pages: int
    chunks: int
    characters: int


def ingest_file(path: Path, *, doc_id: str, filename: str, index: VectorIndex, settings: Settings) -> IngestResult:
    pages = load_document(path, doc_id=doc_id, filename=filename)
    if not pages:
        raise ValueError("No extractable text found (scanned PDF? use the app's camera OCR instead)")
    chunks = split_documents(pages, chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap)
    index.add(chunks)
    return IngestResult(pages=len(pages), chunks=len(chunks), characters=sum(len(p.page_content) for p in pages))
