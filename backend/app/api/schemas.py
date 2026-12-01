from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


class IntentHint(BaseModel):
    """Prediction from the Flutter app's on-device TFLite intent classifier."""
    label: Literal["ask_documents", "summarize", "chit_chat"]
    confidence: float = Field(ge=0, le=1)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    thread_id: Optional[str] = None
    doc_ids: Optional[list[str]] = None
    provider: Optional[Literal["openai", "gemini"]] = None
    intent_hint: Optional[IntentHint] = None


class TextDocumentRequest(BaseModel):
    """Text captured on device (ML Kit OCR) to be indexed as a document."""
    title: str = Field(min_length=1, max_length=200)
    text: str = Field(min_length=1, max_length=500_000)
    language: Optional[str] = None
