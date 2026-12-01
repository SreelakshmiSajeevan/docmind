"""Wires settings, models, vector index, registry and graphs together."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from langgraph.checkpoint.memory import MemorySaver

from app.config import Settings
from app.graph.workflow import build_graph
from app.llm.providers import ProviderNotConfigured, get_chat_model, get_embeddings
from app.rag.registry import DocumentRegistry
from app.rag.vector_index import VectorIndex


class Services:
    def __init__(self, settings: Settings, *, persist: bool = True):
        self.settings = settings
        data = Path(settings.data_dir)
        self.upload_dir = data / "uploads"
        self.upload_dir.mkdir(parents=True, exist_ok=True)

        # Start even without API keys so /api/health can explain what is missing;
        # endpoints that need the index return 503 until it is configured.
        self.config_error: Optional[str] = None
        self.index: Optional[VectorIndex] = None
        try:
            self.index = VectorIndex(
                get_embeddings(settings),
                persist_dir=str(data / "chroma") if persist else None,
                collection=settings.collection_name,
            )
        except ProviderNotConfigured as e:
            self.config_error = f"{e}. Add it to backend/.env and restart."
        self.registry = DocumentRegistry(data / "documents.json")
        # One checkpointer shared by every provider's graph, so a conversation
        # can switch between OpenAI and Gemini mid-thread and keep its memory.
        self.checkpointer = MemorySaver()
        self._graphs: dict[str, object] = {}

    def require_index(self) -> VectorIndex:
        if self.index is None:
            raise ProviderNotConfigured(self.config_error or "Embeddings are not configured")
        return self.index

    def graph(self, provider: Optional[str] = None):
        self.require_index()
        provider = provider or self.settings.llm_provider
        if provider not in self._graphs:
            llm = get_chat_model(provider, self.settings)
            self._graphs[provider] = build_graph(llm, self.index, self.settings, self.checkpointer)
        return self._graphs[provider]
