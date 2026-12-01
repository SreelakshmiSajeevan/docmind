"""Runs the graph and turns LangGraph's stream into simple app events."""
from __future__ import annotations

from typing import AsyncIterator, Optional

from langchain_core.messages import AIMessageChunk

from app.chains.chains import message_text
from app.graph.workflow import ANSWER_NODES, initial_state


def _chunk_text(chunk) -> str:
    content = getattr(chunk, "content", "")
    if isinstance(content, str):
        return content
    return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)


async def stream_events(
    graph, *, question: str, thread_id: str, doc_ids: Optional[list[str]] = None, intent_hint: Optional[dict] = None
) -> AsyncIterator[dict]:
    """Yields: route, step, token, citations, done."""
    config = {"configurable": {"thread_id": thread_id}}
    inputs = initial_state(question, doc_ids, intent_hint)
    emitted: set[str] = set()  # answer nodes whose text has already been sent

    async for mode, payload in graph.astream(inputs, config, stream_mode=["messages", "updates"]):
        if mode == "messages":
            chunk, meta = payload
            node = meta.get("langgraph_node")
            if node not in ANSWER_NODES:
                continue
            # Token chunks arrive as AIMessageChunk; LangGraph then also emits the
            # complete AIMessage written to state. Send that one only if the model
            # did not stream (otherwise the answer would be duplicated).
            if not isinstance(chunk, AIMessageChunk) and node in emitted:
                continue
            text = _chunk_text(chunk)
            if text:
                emitted.add(node)
                yield {"type": "token", "text": text}
            continue

        for node, update in payload.items():
            update = update or {}
            yield {"type": "step", "node": node}
            if node == "route":
                yield {"type": "route", "route": update.get("route"), "source": update.get("route_source")}
            elif node == "no_answer" and node not in emitted:
                emitted.add(node)
                yield {"type": "token", "text": message_text(update["messages"][-1])}
            if "citations" in update and node in ANSWER_NODES:
                yield {"type": "citations", "citations": update["citations"]}

    yield {"type": "done", "thread_id": thread_id}


async def run_once(graph, *, question: str, thread_id: str, doc_ids=None, intent_hint=None) -> dict:
    config = {"configurable": {"thread_id": thread_id}}
    state = await graph.ainvoke(initial_state(question, doc_ids, intent_hint), config)
    return {
        "answer": message_text(state["messages"][-1]),
        "route": state.get("route"),
        "route_source": state.get("route_source"),
        "citations": state.get("citations", []),
        "thread_id": thread_id,
    }
