"""Evaluate retrieval quality (and optionally answers) on the sample corpus.

    python -m eval.run_eval                 # retrieval only: hit@k, MRR
    python -m eval.run_eval --answers       # + LangGraph answers: keyword accuracy, citation rate

Uses the providers configured in .env. Runs on a throwaway in-memory index.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
import uuid
from pathlib import Path

from app.config import get_settings
from app.graph.runner import run_once
from app.graph.workflow import build_graph
from app.llm.providers import get_chat_model, get_embeddings
from app.rag.ingest import ingest_file
from app.rag.retriever import HybridRetriever
from app.rag.vector_index import VectorIndex

HERE = Path(__file__).parent


def build_index(settings) -> VectorIndex:
    index = VectorIndex(get_embeddings(settings), persist_dir=None, collection=f"eval-{uuid.uuid4().hex[:8]}")
    for path in sorted((HERE / "sample_docs").glob("*.md")):
        ingest_file(path, doc_id=path.stem, filename=path.name, index=index, settings=settings)
    return index


def eval_retrieval(index, settings, cases, mode: str) -> dict:
    retriever = HybridRetriever(index=index, k=settings.retrieval_k, fetch_k=settings.retrieval_fetch_k)
    hits, rr, latencies = 0, 0.0, []
    for case in cases:
        t = time.perf_counter()
        if mode == "hybrid":
            docs = retriever.invoke(case["question"])
        elif mode == "semantic":
            docs = [d for d, _ in index.semantic_search(case["question"], settings.retrieval_k)]
        else:
            docs = [d for d, _ in index.keyword_search(case["question"], settings.retrieval_k)]
        latencies.append((time.perf_counter() - t) * 1000)
        rank = next((i for i, d in enumerate(docs, 1)
                     if d.metadata["source"] == case["source"]
                     and any(a.lower() in d.page_content.lower() for a in case["answer_contains"])), None)
        if rank:
            hits += 1
            rr += 1 / rank
    n = len(cases)
    return {"mode": mode, f"hit@{settings.retrieval_k}": round(hits / n, 3), "mrr": round(rr / n, 3),
            "avg_ms": round(sum(latencies) / n, 1)}


async def eval_answers(index, settings, cases) -> dict:
    graph = build_graph(get_chat_model(settings=settings), index, settings)
    correct = cited = 0
    for case in cases:
        out = await run_once(graph, question=case["question"], thread_id=uuid.uuid4().hex)
        if all(a.lower() in out["answer"].lower() for a in case["answer_contains"]):
            correct += 1
        if any(c["source"] == case["source"] for c in out["citations"]):
            cited += 1
    n = len(cases)
    return {"answer_accuracy": round(correct / n, 3), "correct_citation_rate": round(cited / n, 3)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--answers", action="store_true", help="also evaluate end-to-end answers")
    args = parser.parse_args()

    settings = get_settings()
    cases = json.loads((HERE / "questions.json").read_text())
    index = build_index(settings)
    print(f"Indexed {index.count()} chunks · embeddings={settings.embedding_provider} · {len(cases)} questions\n")
    for mode in ("keyword", "semantic", "hybrid"):
        print(eval_retrieval(index, settings, cases, mode))
    if args.answers:
        print(asyncio.run(eval_answers(index, settings, cases)))


if __name__ == "__main__":
    main()
