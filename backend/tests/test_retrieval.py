from langchain_core.documents import Document

from app.rag.retriever import HybridRetriever, reciprocal_rank_fusion


def _d(cid):
    return Document(page_content=cid, metadata={"chunk_id": cid})


def test_rrf_rewards_documents_ranked_well_in_both_lists():
    fused = reciprocal_rank_fusion([[_d("a"), _d("b"), _d("c")], [_d("b"), _d("d")]])
    assert fused[0].metadata["chunk_id"] == "b"
    assert {d.metadata["chunk_id"] for d in fused} == {"a", "b", "c", "d"}


def test_keyword_search_ranks_exact_terms_first(index):
    docs = index.keyword_search("How many days of annual leave do I get?", k=3)
    assert docs[0][0].metadata["doc_id"] == "leave"


def test_hybrid_retriever_fuses_both_retrievers(index):
    # Fake embeddings carry no meaning, so BM25 must pull the right chunk into the top 2.
    docs = HybridRetriever(index=index, k=2).invoke("How many days of annual leave do I get?")
    assert "leave" in [d.metadata["doc_id"] for d in docs]
    assert all("rrf_score" in d.metadata for d in docs)


def test_hybrid_retriever_filters_by_document(index):
    docs = HybridRetriever(index=index, k=3, doc_ids=["expenses"]).invoke("annual leave")
    assert docs and all(d.metadata["doc_id"] == "expenses" for d in docs)
