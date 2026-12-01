import uuid

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

from app.config import Settings
from app.rag.chunking import split_documents
from app.rag.vector_index import VectorIndex

HANDBOOK = {
    "leave": "Annual leave: every employee receives 24 days of paid annual leave per calendar year. "
             "Unused leave up to 5 days can be carried over to the next year.",
    "remote": "Remote work: employees may work remotely up to 3 days per week with manager approval. "
              "A monthly internet allowance of 40 USD is paid for remote work.",
    "expenses": "Expense claims must be submitted within 30 days with original receipts. "
                "Claims above 500 USD require director approval.",
}


@pytest.fixture
def settings(tmp_path):
    return Settings(embedding_provider="fake", data_dir=str(tmp_path), chunk_size=300, chunk_overlap=30)


@pytest.fixture
def index(settings):
    idx = VectorIndex(DeterministicFakeEmbedding(size=64), persist_dir=None, collection=f"test-{uuid.uuid4().hex}")
    docs = [Document(page_content=text, metadata={"doc_id": key, "source": f"{key}.md"}) for key, text in HANDBOOK.items()]
    idx.add(split_documents(docs, chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap))
    return idx
