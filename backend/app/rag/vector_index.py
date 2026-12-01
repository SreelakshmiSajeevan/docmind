"""Vector store (Chroma, cosine) plus an in-memory BM25 keyword index."""
from __future__ import annotations

import re
import threading
from typing import Optional

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from rank_bm25 import BM25Okapi

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def _doc_filter(doc_ids: Optional[list[str]]) -> Optional[dict]:
    if not doc_ids:
        return None
    if len(doc_ids) == 1:
        return {"doc_id": doc_ids[0]}
    return {"doc_id": {"$in": doc_ids}}


class VectorIndex:
    def __init__(self, embeddings: Embeddings, *, persist_dir: Optional[str], collection: str):
        self.store = Chroma(
            collection_name=collection,
            embedding_function=embeddings,
            persist_directory=persist_dir,
            collection_metadata={"hnsw:space": "cosine"},
        )
        self._lock = threading.Lock()
        self._bm25: Optional[BM25Okapi] = None
        self._bm25_docs: list[Document] = []

    # ---- writes -------------------------------------------------------
    def add(self, chunks: list[Document], batch_size: int = 64) -> None:
        # Embed in batches to stay under provider request limits.
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            self.store.add_documents(batch, ids=[c.metadata["chunk_id"] for c in batch])
        self._invalidate()

    def delete_document(self, doc_id: str) -> None:
        self.store.delete(where={"doc_id": doc_id})
        self._invalidate()

    def _invalidate(self) -> None:
        with self._lock:
            self._bm25 = None

    # ---- reads --------------------------------------------------------
    def chunks(self, doc_ids: Optional[list[str]] = None) -> list[Document]:
        data = self.store.get(where=_doc_filter(doc_ids), include=["documents", "metadatas"])
        docs = [Document(page_content=t, metadata=m or {}) for t, m in zip(data["documents"], data["metadatas"])]
        return sorted(docs, key=lambda d: (d.metadata.get("doc_id", ""), d.metadata.get("chunk_index", 0)))

    def count(self) -> int:
        return len(self.store.get(include=[])["ids"])

    def semantic_search(self, query: str, k: int, doc_ids: Optional[list[str]] = None) -> list[tuple[Document, float]]:
        if self.count() == 0:
            return []
        hits = self.store.similarity_search_with_score(query, k=k, filter=_doc_filter(doc_ids))
        # Collection uses cosine distance; convert to cosine similarity.
        return [(doc, 1.0 - float(distance)) for doc, distance in hits]

    def keyword_search(self, query: str, k: int, doc_ids: Optional[list[str]] = None) -> list[tuple[Document, float]]:
        with self._lock:
            if self._bm25 is None:
                self._bm25_docs = self.chunks()
                corpus = [tokenize(d.page_content) for d in self._bm25_docs]
                self._bm25 = BM25Okapi(corpus) if corpus else None
            bm25, docs = self._bm25, self._bm25_docs
        if bm25 is None:
            return []
        scores = bm25.get_scores(tokenize(query))
        allowed = set(doc_ids) if doc_ids else None
        ranked = sorted(
            ((d, float(s)) for d, s in zip(docs, scores) if s > 0 and (allowed is None or d.metadata.get("doc_id") in allowed)),
            key=lambda x: x[1],
            reverse=True,
        )
        return ranked[:k]
