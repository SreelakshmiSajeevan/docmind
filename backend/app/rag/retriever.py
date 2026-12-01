"""Hybrid retriever: semantic (vector) + keyword (BM25) merged with RRF.

Implemented as a LangChain `BaseRetriever`, so it plugs into any chain
(`retriever.invoke(query)`) and shows up in LangSmith traces.
"""
from __future__ import annotations

from typing import Optional

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from app.rag.vector_index import VectorIndex


def reciprocal_rank_fusion(result_lists: list[list[Document]], k: int = 60) -> list[Document]:
    """score(d) = sum over lists of 1 / (k + rank). Robust to different score scales."""
    scores: dict[str, float] = {}
    docs: dict[str, Document] = {}
    for results in result_lists:
        for rank, doc in enumerate(results, start=1):
            key = doc.metadata.get("chunk_id") or doc.page_content
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
            docs.setdefault(key, doc)
    ordered = sorted(scores, key=scores.get, reverse=True)
    out = []
    for key in ordered:
        d = docs[key]
        out.append(Document(page_content=d.page_content, metadata={**d.metadata, "rrf_score": round(scores[key], 5)}))
    return out


class HybridRetriever(BaseRetriever):
    index: VectorIndex
    k: int = 6
    fetch_k: int = 20
    rrf_k: int = 60
    doc_ids: Optional[list[str]] = None

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        semantic = [d for d, _ in self.index.semantic_search(query, self.fetch_k, self.doc_ids)]
        keyword = [d for d, _ in self.index.keyword_search(query, self.fetch_k, self.doc_ids)]
        return reciprocal_rank_fusion([semantic, keyword], k=self.rrf_k)[: self.k]
