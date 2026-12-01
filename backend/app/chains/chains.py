"""LCEL chains (prompt | model | parser) plus helpers to format context."""
from __future__ import annotations

import re
from dataclasses import dataclass

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AnyMessage, BaseMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import Runnable

from app.chains import prompts

ROUTES = ("rag", "summarize", "chat")


@dataclass
class Chains:
    router: Runnable
    condense: Runnable
    expand: Runnable
    grader: Runnable
    answer: Runnable
    chat: Runnable
    map_summary: Runnable
    summary: Runnable


def build_chains(llm: BaseChatModel) -> Chains:
    parse = StrOutputParser()
    return Chains(
        router=prompts.ROUTER_PROMPT | llm | parse,
        condense=prompts.CONDENSE_PROMPT | llm | parse,
        expand=prompts.EXPAND_PROMPT | llm | parse,
        grader=prompts.GRADER_PROMPT | llm | parse,
        answer=prompts.ANSWER_PROMPT | llm | parse,
        chat=prompts.CHAT_PROMPT | llm | parse,
        map_summary=prompts.MAP_SUMMARY_PROMPT | llm | parse,
        summary=prompts.SUMMARY_PROMPT | llm | parse,
    )


# ---- parsing helpers ------------------------------------------------------

def parse_route(raw: str, default: str = "rag") -> str:
    text = raw.strip().lower()
    for route in ROUTES:
        if text.startswith(route):
            return route
    for route in ROUTES:
        if route in text:
            return route
    return default


def parse_indices(raw: str, n: int) -> list[int]:
    """'1, 3' -> [0, 2]  (1-based passage numbers -> 0-based indices)."""
    out: list[int] = []
    for m in re.findall(r"\d+", raw):
        i = int(m) - 1
        if 0 <= i < n and i not in out:
            out.append(i)
    return out


def cited_numbers(answer: str) -> list[int]:
    return sorted({int(m) for m in re.findall(r"\[(\d+)\]", answer)})


# ---- formatting helpers ---------------------------------------------------

def message_text(message: BaseMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)


def format_history(messages: list[AnyMessage]) -> str:
    if not messages:
        return "(none)"
    role = {"human": "User", "ai": "Assistant"}
    return "\n".join(f"{role.get(m.type, m.type)}: {message_text(m)}" for m in messages)


def source_label(meta: dict) -> str:
    label = meta.get("source", "document")
    if meta.get("page"):
        label += f" p.{meta['page']}"
    return label


def format_context(docs: list[dict]) -> str:
    return "\n\n".join(f"[{i}] ({source_label(d['metadata'])})\n{d['page_content']}" for i, d in enumerate(docs, start=1))


def format_numbered(docs: list[dict], max_chars: int = 700) -> str:
    return "\n\n".join(f"{i}. {d['page_content'][:max_chars]}" for i, d in enumerate(docs, start=1))


def build_citations(docs: list[dict], answer: str) -> list[dict]:
    used = cited_numbers(answer)
    numbers = [n for n in used if 1 <= n <= len(docs)]
    out = []
    for n in numbers:
        meta = docs[n - 1]["metadata"]
        out.append({
            "n": n,
            "doc_id": meta.get("doc_id"),
            "source": meta.get("source"),
            "page": meta.get("page"),
            "chunk_id": meta.get("chunk_id"),
            "snippet": docs[n - 1]["page_content"][:280],
        })
    return out
