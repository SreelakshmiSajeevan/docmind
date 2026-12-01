"""LangGraph workflow tests with a scripted fake LLM (no API keys needed)."""
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from app.graph.runner import run_once, stream_events
from app.graph.workflow import NO_ANSWER, build_graph


async def test_rag_route_generates_grounded_answer_with_citations(index, settings):
    llm = FakeListChatModel(responses=["rag", "1", "You get 24 days of paid leave [1]."])
    graph = build_graph(llm, index, settings)
    out = await run_once(graph, question="How much annual leave do I get?", thread_id="t1")
    assert out["route"] == "rag" and out["route_source"] == "llm"
    assert "24 days" in out["answer"]
    assert out["citations"][0]["source"] == "leave.md"


async def test_on_device_intent_hint_skips_llm_router(index, settings):
    # No "rag" response scripted: the router LLM must not be called.
    llm = FakeListChatModel(responses=["1", "Answer [1]."])
    graph = build_graph(llm, index, settings)
    out = await run_once(graph, question="leave policy?", thread_id="t2",
                         intent_hint={"label": "ask_documents", "confidence": 0.97})
    assert out["route_source"] == "on_device"
    assert out["answer"] == "Answer [1]."


async def test_irrelevant_chunks_retry_then_no_answer(index, settings):
    llm = FakeListChatModel(responses=["rag", "none", "parking policy rules", "none"])
    graph = build_graph(llm, index, settings)
    out = await run_once(graph, question="Where do I park?", thread_id="t3")
    assert out["answer"] == NO_ANSWER and out["citations"] == []


async def test_follow_up_question_is_condensed_using_memory(index, settings):
    llm = FakeListChatModel(responses=[
        "rag", "1", "24 days [1].",                                  # turn 1
        "rag", "how much internet allowance for remote work", "1", "40 USD [1].",  # turn 2
    ])
    graph = build_graph(llm, index, settings)
    await run_once(graph, question="How much leave?", thread_id="t4")
    out = await run_once(graph, question="And the internet allowance?", thread_id="t4")
    state = await graph.aget_state({"configurable": {"thread_id": "t4"}})
    assert state.values["search_query"] == "how much internet allowance for remote work"
    assert len(state.values["messages"]) == 4
    assert out["citations"][0]["doc_id"] == "remote"


async def test_stream_emits_route_tokens_citations_done(index, settings):
    llm = FakeListChatModel(responses=["rag", "1", "24 days [1]."])
    graph = build_graph(llm, index, settings)
    events = [e async for e in stream_events(graph, question="leave?", thread_id="t5")]
    types = [e["type"] for e in events]
    assert {"type": "route", "route": "rag", "source": "llm"} in events
    assert "".join(e["text"] for e in events if e["type"] == "token") == "24 days [1]."
    assert types[-1] == "done" and "citations" in types
