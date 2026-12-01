"""Application settings loaded from environment variables / .env."""
from __future__ import annotations

from functools import lru_cache
from typing import Literal, Optional

from pydantic_settings import BaseSettings, SettingsConfigDict

ChatProvider = Literal["openai", "gemini"]
EmbeddingProvider = Literal["openai", "gemini", "fake"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    llm_provider: ChatProvider = "openai"
    embedding_provider: EmbeddingProvider = "openai"

    openai_api_key: Optional[str] = None
    google_api_key: Optional[str] = None

    openai_chat_model: str = "gpt-4.1-mini"
    openai_embedding_model: str = "text-embedding-3-small"
    gemini_chat_model: str = "gemini-2.5-flash"
    gemini_embedding_model: str = "models/gemini-embedding-001"

    data_dir: str = "./data"
    collection_name: str = "docmind"

    # Chunking
    chunk_size: int = 1000
    chunk_overlap: int = 150

    # Retrieval
    retrieval_k: int = 6          # chunks passed to the LLM
    retrieval_fetch_k: int = 20   # candidates per retriever before fusion
    rrf_k: int = 60               # reciprocal-rank-fusion constant

    # Conversation
    history_turns: int = 6

    # When the Flutter app's on-device TFLite intent model is at least this
    # confident, the LangGraph router trusts it and skips the LLM routing call.
    intent_hint_threshold: float = 0.85

    cors_origins: list[str] = ["*"]

    def available_chat_providers(self) -> list[str]:
        out = []
        if self.openai_api_key:
            out.append("openai")
        if self.google_api_key:
            out.append("gemini")
        return out


@lru_cache
def get_settings() -> Settings:
    return Settings()
