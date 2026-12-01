"""Document loading with LangChain document loaders."""
from __future__ import annotations

import re
from pathlib import Path

from langchain_community.document_loaders import Docx2txtLoader, PyPDFLoader, TextLoader
from langchain_core.documents import Document

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}


class UnsupportedFileType(ValueError):
    pass


def _loader_for(path: Path):
    ext = path.suffix.lower()
    if ext == ".pdf":
        return PyPDFLoader(str(path))
    if ext == ".docx":
        return Docx2txtLoader(str(path))
    if ext in {".txt", ".md"}:
        return TextLoader(str(path), encoding="utf-8", autodetect_encoding=True)
    raise UnsupportedFileType(f"Unsupported file type '{ext}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}")


def clean_text(text: str) -> str:
    """Normalise whitespace while keeping paragraph breaks (the splitter uses them)."""
    text = text.replace("\r\n", "\n").replace(" ", " ")
    text = re.sub(r"-\n(?=\w)", "", text)          # re-join hyphenated line breaks from PDFs
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_document(path: Path, *, doc_id: str, filename: str) -> list[Document]:
    """Load a file into LangChain Documents (one per PDF page, one for other types)."""
    raw = _loader_for(path).load()
    docs: list[Document] = []
    for d in raw:
        text = clean_text(d.page_content)
        if not text:
            continue
        metadata = {"doc_id": doc_id, "source": filename}
        if "page" in d.metadata:  # PyPDFLoader pages are 0-based
            metadata["page"] = int(d.metadata["page"]) + 1
        docs.append(Document(page_content=text, metadata=metadata))
    return docs
