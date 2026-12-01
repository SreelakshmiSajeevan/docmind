from langchain_core.documents import Document

from app.rag.chunking import split_documents
from app.rag.loaders import clean_text


def test_clean_text_normalises_whitespace_and_hyphenation():
    raw = "Docu-\nment   chunking\r\n\r\n\r\n\r\nNext   paragraph"
    assert clean_text(raw) == "Document chunking\n\nNext paragraph"


def test_chunks_respect_size_and_carry_metadata():
    text = "\n\n".join(f"Paragraph {i}. " + "word " * 40 for i in range(10))
    chunks = split_documents([Document(page_content=text, metadata={"doc_id": "d1", "source": "a.md"})],
                             chunk_size=300, chunk_overlap=30)
    assert len(chunks) > 3
    assert all(len(c.page_content) <= 300 for c in chunks)
    assert [c.metadata["chunk_index"] for c in chunks] == list(range(len(chunks)))
    assert all(c.metadata["chunk_id"].startswith("d1:") and c.metadata["source"] == "a.md" for c in chunks)


def test_duplicate_chunks_are_removed():
    page = Document(page_content="Confidential footer", metadata={"doc_id": "d1", "source": "a.pdf"})
    chunks = split_documents([page, page], chunk_size=300, chunk_overlap=0)
    assert len(chunks) == 1
