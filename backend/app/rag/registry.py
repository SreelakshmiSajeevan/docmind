"""Tiny JSON-backed registry of uploaded documents."""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Optional

from pydantic import BaseModel


class DocumentRecord(BaseModel):
    id: str
    filename: str
    source: str = "upload"            # upload | ocr
    language: Optional[str] = None    # detected on device by ML Kit
    size_bytes: int = 0
    pages: int = 0
    chunks: int = 0
    characters: int = 0
    created_at: str


class DocumentRegistry:
    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()
        self._docs: dict[str, DocumentRecord] = {}
        if path.exists():
            for raw in json.loads(path.read_text()):
                rec = DocumentRecord(**raw)
                self._docs[rec.id] = rec

    def _save(self) -> None:
        self.path.write_text(json.dumps([d.model_dump() for d in self._docs.values()], indent=2))

    def add(self, rec: DocumentRecord) -> None:
        with self._lock:
            self._docs[rec.id] = rec
            self._save()

    def remove(self, doc_id: str) -> Optional[DocumentRecord]:
        with self._lock:
            rec = self._docs.pop(doc_id, None)
            self._save()
            return rec

    def get(self, doc_id: str) -> Optional[DocumentRecord]:
        return self._docs.get(doc_id)

    def all(self) -> list[DocumentRecord]:
        return sorted(self._docs.values(), key=lambda d: d.created_at, reverse=True)
