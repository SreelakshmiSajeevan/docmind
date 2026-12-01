"""LangGraph workflow: a stateful, multi-step agent with routing.

                 ┌──────── chat ───────────────────────────────┐
  START → route ─┼──────── summarize_map → summarize ──────────┼→ END
                 └─ rag → rewrite → retrieve → grade ─┬→ generate ┘
                                       ▲              ├→ expand_query ┐
                                       └──────────────┼───────────────┘
                                                      └→ no_answer → END

* route        – on-device TFLite intent hint (if confident) or LLM router
* rewrite      – condenses follow-ups into a standalone query using history
* retrieve     – hybrid vector + BM25 retrieval (RRF)
* grade        – LLM keeps only relevant chunks (corrective RAG)
* expand_query – one retry with a reformulated query when nothing is relevant
* generate     – grounded answer with [n] citations
* Conversation memory is persisted per thread_id by the checkpointer.
"""
from __future__ import annotations

from typing import Annotated, Optional, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from app.chains.chains import (
    build_chains,
    build_citations,
    format_context,
    format_history,
    format_numbered,
    parse_indices,
    parse_route,
)
from app.config import Settings
from app.rag.retriever import HybridRetriever
from app.rag.vector_index import VectorIndex

# Nodes whose LLM tokens are user-facing (streamed to the app).
ANSWER_NODES = {"generate", "chat", "summarize", "no_answer"}

INTENT_TO_ROUTE = {"ask_documents": "rag", "summarize": "summarize", "chit_chat": "chat"}

NO_ANSWER = (
    "I couldn't find anything about that in your documents. "
    "Try rephrasing the question, or select a different document."
)


class GraphState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    question: str
    doc_ids: Optional[list[str]]
    intent_hint: Optional[dict]   # {"label": "summarize", "confidence": 0.93} from TFLite
    route: str
    route_source: str             # on_device | llm | rule
    search_query: str
    documents: list[dict]
    citations: list[dict]
    retries: int
    summary_notes: list[str]


def _doc_to_dict(doc) -> dict:
    return {"page_content": doc.page_content, "metadata": dict(doc.metadata)}


def build_graph(llm: BaseChatModel, index: VectorIndex, settings: Settings, checkpointer=None):
    chains = build_chains(llm)

    def history(state: GraphState) -> list[AnyMessage]:
        prior = state.get("messages", [])[:-1]
        return prior[-settings.history_turns * 2 :]

    # ---- nodes ---------------------------------------------------------
    async def route(state: GraphState, config: RunnableConfig) -> dict:
        if index.count() == 0:
            return {"route": "chat", "route_source": "rule"}
        hint = state.get("intent_hint") or {}
        if hint.get("label") in INTENT_TO_ROUTE and hint.get("confidence", 0) >= settings.intent_hint_threshold:
            return {"route": INTENT_TO_ROUTE[hint["label"]], "route_source": "on_device"}
        raw = await chains.router.ainvoke(
            {"question": state["question"], "history": format_history(history(state))}, config
        )
        return {"route": parse_route(raw), "route_source": "llm"}

    async def rewrite(state: GraphState, config: RunnableConfig) -> dict:
        prior = history(state)
        if not prior:
            return {"search_query": state["question"]}
        query = await chains.condense.ainvoke(
            {"history": format_history(prior), "question": state["question"]}, config
        )
        return {"search_query": query.strip() or state["question"]}

    async def retrieve(state: GraphState, config: RunnableConfig) -> dict:
        retriever = HybridRetriever(
            index=index,
            k=settings.retrieval_k,
            fetch_k=settings.retrieval_fetch_k,
            rrf_k=settings.rrf_k,
            doc_ids=state.get("doc_ids") or None,
        )
        docs = await retriever.ainvoke(state["search_query"], config)
        return {"documents": [_doc_to_dict(d) for d in docs]}

    async def grade(state: GraphState, config: RunnableConfig) -> dict:
        docs = state.get("documents", [])
        if not docs:
            return {"documents": []}
        raw = await chains.grader.ainvoke(
            {"question": state["search_query"], "chunks": format_numbered(docs)}, config
        )
        return {"documents": [docs[i] for i in parse_indices(raw, len(docs))]}

    async def expand_query(state: GraphState, config: RunnableConfig) -> dict:
        query = await chains.expand.ainvoke({"question": state["search_query"]}, config)
        return {"search_query": query.strip() or state["search_query"], "retries": state.get("retries", 0) + 1}

    async def generate(state: GraphState, config: RunnableConfig) -> dict:
        docs = state["documents"]
        answer = await chains.answer.ainvoke(
            {"context": format_context(docs), "history": history(state), "question": state["question"]}, config
        )
        return {"messages": [AIMessage(content=answer)], "citations": build_citations(docs, answer)}

    async def no_answer(state: GraphState) -> dict:
        return {"messages": [AIMessage(content=NO_ANSWER)], "citations": []}

    async def chat(state: GraphState, config: RunnableConfig) -> dict:
        answer = await chains.chat.ainvoke({"history": history(state), "question": state["question"]}, config)
        return {"messages": [AIMessage(content=answer)], "citations": []}

    async def summarize_map(state: GraphState, config: RunnableConfig) -> dict:
        """Map step of map-reduce summarisation: summarise ~8k-char groups in parallel."""
        chunks = index.chunks(state.get("doc_ids") or None)
        groups, current = [], ""
        for c in chunks:
            if current and len(current) + len(c.page_content) > 8000:
                groups.append(current)
                current = ""
            current += c.page_content + "\n\n"
        if current:
            groups.append(current)
        if len(groups) <= 1:
            return {"summary_notes": groups}
        notes = await chains.map_summary.abatch([{"text": g} for g in groups[:12]], config)
        return {"summary_notes": notes}

    async def summarize(state: GraphState, config: RunnableConfig) -> dict:
        notes = "\n\n".join(state.get("summary_notes", [])) or "(no content)"
        answer = await chains.summary.ainvoke({"question": state["question"], "text": notes}, config)
        return {"messages": [AIMessage(content=answer)], "citations": []}

    # ---- edges ---------------------------------------------------------
    def after_route(state: GraphState) -> str:
        return {"rag": "rewrite", "summarize": "summarize_map"}.get(state["route"], "chat")

    def after_grade(state: GraphState) -> str:
        if state.get("documents"):
            return "generate"
        if state.get("retries", 0) < 1:
            return "expand_query"
        return "no_answer"

    g = StateGraph(GraphState)
    for name, fn in [
        ("route", route), ("rewrite", rewrite), ("retrieve", retrieve), ("grade", grade),
        ("expand_query", expand_query), ("generate", generate), ("no_answer", no_answer),
        ("chat", chat), ("summarize_map", summarize_map), ("summarize", summarize),
    ]:
        g.add_node(name, fn)

    g.add_edge(START, "route")
    g.add_conditional_edges("route", after_route, ["rewrite", "summarize_map", "chat"])
    g.add_edge("rewrite", "retrieve")
    g.add_edge("retrieve", "grade")
    g.add_conditional_edges("grade", after_grade, ["generate", "expand_query", "no_answer"])
    g.add_edge("expand_query", "retrieve")
    g.add_edge("summarize_map", "summarize")
    for terminal in ("generate", "no_answer", "chat", "summarize"):
        g.add_edge(terminal, END)

    return g.compile(checkpointer=checkpointer or MemorySaver())


def initial_state(question: str, doc_ids: Optional[list[str]] = None, intent_hint: Optional[dict] = None) -> dict:
    """Input for one turn. Per-turn keys are reset; `messages` accumulates via the checkpointer."""
    from langchain_core.messages import HumanMessage

    return {
        "messages": [HumanMessage(content=question)],
        "question": question,
        "doc_ids": doc_ids,
        "intent_hint": intent_hint,
        "documents": [],
        "citations": [],
        "retries": 0,
        "summary_notes": [],
    }
