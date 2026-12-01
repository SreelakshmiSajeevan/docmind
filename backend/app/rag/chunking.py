"""Document chunking: structure-aware recursive splitting with overlap."""
from __future__ import annotations

import hashlib

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Try the biggest structural boundary first (markdown headings, paragraphs),
# then fall back to lines, sentences and words.
SEPARATORS = ["\n# ", "\n## ", "\n### ", "\n\n", "\n", ". ", "? ", "! ", " ", ""]


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def split_documents(docs: list[Document], *, chunk_size: int, chunk_overlap: int) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=SEPARATORS,
        add_start_index=True,
        strip_whitespace=True,
    )
    chunks = splitter.split_documents(docs)

    seen: set[str] = set()
    unique: list[Document] = []
    for chunk in chunks:
        # Content-addressed ids: re-ingesting the same text is idempotent and
        # duplicate chunks (repeated headers/footers) are embedded only once.
        chunk_id = f"{chunk.metadata['doc_id']}:{content_hash(chunk.page_content)}"
        if chunk_id in seen:
            continue
        seen.add(chunk_id)
        chunk.metadata["chunk_id"] = chunk_id
        chunk.metadata["chunk_index"] = len(unique)
        unique.append(chunk)
    return unique
