"""Model factories: one place that knows about OpenAI and Google Gemini.

Everything else in the app talks to LangChain's provider-agnostic
`BaseChatModel` / `Embeddings` interfaces, so switching provider is a config
change (or a per-request flag from the Flutter app).
"""
from __future__ import annotations

from typing import Optional

from langchain_core.embeddings import DeterministicFakeEmbedding, Embeddings
from langchain_core.language_models import BaseChatModel

from app.config import Settings, get_settings


class ProviderNotConfigured(RuntimeError):
    pass


def get_chat_model(provider: Optional[str] = None, settings: Optional[Settings] = None) -> BaseChatModel:
    s = settings or get_settings()
    provider = provider or s.llm_provider

    if provider == "openai":
        if not s.openai_api_key:
            raise ProviderNotConfigured("OPENAI_API_KEY is not set")
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=s.openai_chat_model, api_key=s.openai_api_key, temperature=0.1, streaming=True)

    if provider == "gemini":
        if not s.google_api_key:
            raise ProviderNotConfigured("GOOGLE_API_KEY is not set")
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model=s.gemini_chat_model, google_api_key=s.google_api_key, temperature=0.1)

    raise ProviderNotConfigured(f"Unknown chat provider: {provider}")


def get_embeddings(settings: Optional[Settings] = None) -> Embeddings:
    s = settings or get_settings()
    provider = s.embedding_provider

    if provider == "openai":
        if not s.openai_api_key:
            raise ProviderNotConfigured("OPENAI_API_KEY is not set (needed for embeddings)")
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(model=s.openai_embedding_model, api_key=s.openai_api_key)

    if provider == "gemini":
        if not s.google_api_key:
            raise ProviderNotConfigured("GOOGLE_API_KEY is not set (needed for embeddings)")
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        return GoogleGenerativeAIEmbeddings(model=s.gemini_embedding_model, google_api_key=s.google_api_key)

    if provider == "fake":
        # Deterministic hash-based vectors: no semantics, but lets the whole
        # pipeline run offline (tests, CI). Hybrid search still works via BM25.
        return DeterministicFakeEmbedding(size=256)

    raise ProviderNotConfigured(f"Unknown embedding provider: {provider}")
